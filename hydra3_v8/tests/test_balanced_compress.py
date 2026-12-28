"""Unit tests and latency benchmarks for `hydra3_v8.balanced_compress`."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from hydra3_v8.balanced_compress import (  # noqa: E402
    _apply_stratified_slot_order_1d,
    _apply_stratified_slot_order_batch,
    _batch_box_flight_np,
    _batch_reduce_groups_np,
    _box_flight_tableau_window_1d,
    _compress_batch_box_split_hetero_band,
    _compress_batch_box_split_same_r,
    _compress_batch_tree_fast,
    _extract_independent_rows,
    _prune_globally_collinear_cols,
    _soft_placement_utility_np,
    build_action_diff_compression_features_np,
    build_mahjong_compression_features_np,
    compress_worlds_two_stage_np,
    compute_compression_ess_stats,
    compute_per_action_settlement_control_np,
    order_slots_stratified_prefix_np,
    randomized_moment_compress_1d,
    randomized_moment_compress_batch,
)


def _f32_to_bf16_u16(val: float) -> np.uint16:
    bits = np.asarray(val, dtype=np.float32).view(np.uint32)
    return np.uint16(int(bits) >> 16)


def _sharp_weights(rng: np.random.Generator, k: int, scale: float = 2.15) -> np.ndarray:
    logits = rng.standard_normal(k) * scale
    logits -= float(np.max(logits))
    w = np.exp(logits)
    w /= float(np.sum(w))
    return w


def _shifted_vdc_indices(k_in: int, k_out: int, u0: float) -> np.ndarray:
    """Base-2 randomly shifted Van der Corput indices for uniform `p = 1 / k_in`."""
    bits = max(1, (k_out - 1).bit_length())
    idx = np.arange(k_out, dtype=np.uint64)
    rev = np.zeros(k_out, dtype=np.uint64)
    for b in range(bits):
        rev = (rev << np.uint64(1)) | ((idx >> np.uint64(b)) & np.uint64(1))
    phi2 = rev.astype(np.float64) / float(1 << bits)
    u = np.mod(u0 + phi2, 1.0)
    return np.minimum((u * k_in).astype(np.int32), k_in - 1)


def _assert_compression_invariants(
    p: np.ndarray,
    phi: np.ndarray,
    idx: np.ndarray,
    w: np.ndarray,
    k_target: int,
    *,
    tol_moment: float = 1.0e-11,
) -> None:
    k_in, d_in = int(phi.shape[0]), int(phi.shape[1])
    assert idx.shape == w.shape
    assert idx.dtype == np.int32
    assert w.dtype == np.float64
    assert bool(np.all((idx >= 0) & (idx < k_in)))
    assert bool(np.all(np.isfinite(w)))
    assert bool(np.all(w >= 0.0))
    assert abs(float(np.sum(w)) - 1.0) < 1.0e-12
    n_supp = int(np.sum(w > 0.0))
    assert n_supp <= max(k_target, d_in + 1)
    if d_in <= k_target - 1:
        assert idx.shape[0] == k_target
        assert n_supp <= k_target
    if d_in > 0:
        mom_exact = p @ phi
        mom_comp = w @ phi[idx]
        max_err = float(np.max(np.abs(mom_comp - mom_exact)))
        assert max_err < tol_moment, f"moment error {max_err:.3e} >= {tol_moment:.1e}"


def test_moment_preservation_dense_sharp_and_uniform() -> None:
    """Verify `< 1e-11` exact moment preservation across D={1,10,31} and sharp/uniform weights."""
    rng = np.random.default_rng(202601)
    k_in, k_target = 192, 32

    for d_in in (1, 10, 31):
        for trial in range(12):
            phi = rng.standard_normal((k_in, d_in))
            if trial % 3 == 0:
                # Sharp InfoNCE-like weights (ESS ~ 0.06..0.12).
                p = _sharp_weights(rng, k_in, scale=2.2)
            elif trial % 3 == 1:
                p = np.full(k_in, 1.0 / k_in, dtype=np.float64)
            else:
                # Wildly varying column scales (1e-5 to 1e+5) + constant shifts.
                scales = 10.0 ** rng.uniform(-5.0, 5.0, size=d_in)
                shifts = rng.uniform(-100.0, 100.0, size=d_in)
                phi = phi * scales[None, :] + shifts[None, :]
                p = _sharp_weights(rng, k_in, scale=1.5)

            idx, w = randomized_moment_compress_1d(p, phi, k_target, rng)
            scale_ref = max(1.0, float(np.max(np.abs(p @ phi))))
            _assert_compression_invariants(p, phi, idx, w, k_target, tol_moment=1.0e-11 * scale_ref)


def test_moment_preservation_degenerate_collinear_and_edge_cases() -> None:
    """Verify collinear, all-zero, zero-D, small-support, high-rank, and retain_top_m edge cases."""
    rng = np.random.default_rng(202602)
    k_in, k_target = 192, 32

    # 1. Rank-deficient / collinear / duplicate / constant columns with D = 31 (true rank = 5).
    base = rng.standard_normal((k_in, 4))
    phi_col = np.zeros((k_in, 31), dtype=np.float64)
    phi_col[:, :4] = base
    phi_col[:, 4:10] = base @ rng.standard_normal((4, 6)) + 3.5
    phi_col[:, 10:15] = 7.0  # constant nonzero columns
    phi_col[:, 15:20] = 0.0  # all-zero columns
    phi_col[:, 20:31] = (base[:, :1] > 0.0).astype(np.float64)  # repeated binary column
    for p in (np.full(k_in, 1.0 / k_in), _sharp_weights(rng, k_in, scale=2.0)):
        idx, w = randomized_moment_compress_1d(p, phi_col, k_target, rng)
        _assert_compression_invariants(p, phi_col, idx, w, k_target)
        # Also verify collinear compression with k_target < D + 1 (true rank = 6 <= 10).
        idx10, w10 = randomized_moment_compress_1d(p, phi_col, 10, rng)
        _assert_compression_invariants(p, phi_col, idx10, w10, 10)
        assert int(np.sum(w10 > 0.0)) <= 10

    # 2. All-zero features and D = 0 features.
    p_u = np.full(k_in, 1.0 / k_in, dtype=np.float64)
    for phi_z in (np.zeros((k_in, 16)), np.empty((k_in, 0), dtype=np.float64)):
        idx_z, w_z = randomized_moment_compress_1d(p_u, phi_z, k_target, rng)
        _assert_compression_invariants(p_u, phi_z, idx_z, w_z, k_target)

    # 3. K <= k_target and |supp(p)| <= k_target (padded cleanly to k_target with 0.0 weights).
    p_small = np.array([0.5, 0.3, 0.2], dtype=np.float64)
    phi_small = rng.standard_normal((3, 5))
    idx_s, w_s = randomized_moment_compress_1d(p_small, phi_small, k_target, rng)
    _assert_compression_invariants(p_small, phi_small, idx_s, w_s, k_target)
    assert idx_s.shape == (k_target,)
    assert int(np.sum(w_s > 0.0)) == 3
    assert bool(np.all(w_s[3:] == 0.0))

    p_sparse = np.zeros(k_in, dtype=np.float64)
    p_sparse[[5, 19, 44, 120]] = [0.4, 0.3, 0.2, 0.1]
    phi_full = rng.standard_normal((k_in, 15))
    idx_sp, w_sp = randomized_moment_compress_1d(p_sparse, phi_full, k_target, rng)
    _assert_compression_invariants(p_sparse, phi_full, idx_sp, w_sp, k_target)
    assert int(np.sum(w_sp > 0.0)) == 4
    assert set(idx_sp[:4].tolist()) == {5, 19, 44, 120}

    # 4. retain_top_m > 0: protected regime (m + D + 1 <= k_target) preserves top-m untouched.
    p_top = _sharp_weights(rng, k_in, scale=2.2)
    phi_10 = rng.standard_normal((k_in, 10))
    top4 = np.argsort(-p_top)[:4]
    idx_r, w_r = randomized_moment_compress_1d(p_top, phi_10, k_target, rng, retain_top_m=4)
    _assert_compression_invariants(p_top, phi_10, idx_r, w_r, k_target)
    w_map = {int(i): float(wt) for i, wt in zip(idx_r.tolist(), w_r.tolist()) if wt > 0.0}
    for t_i in top4.tolist():
        assert t_i in w_map
        assert abs(w_map[t_i] - float(p_top[t_i])) < 1.0e-12

    # 5. retain_top_m > 0: tight regime (m + D + 1 > k_target, D=31, k_target=32, m=6)
    # MUST unfreeze so support still reaches <= max(k_target, D + 1) = 32!
    phi_31 = rng.standard_normal((k_in, 31))
    idx_rt, w_rt = randomized_moment_compress_1d(p_top, phi_31, k_target, rng, retain_top_m=6)
    _assert_compression_invariants(p_top, phi_31, idx_rt, w_rt, k_target)
    assert int(np.sum(w_rt > 0.0)) <= k_target

    # 6. Rank overflow (D = 40 >= k_target = 32): support <= D + 1 and exact moments preserved.
    phi_40 = rng.standard_normal((k_in, 40))
    idx_hi, w_hi = randomized_moment_compress_1d(p_u, phi_40, k_target, rng)
    _assert_compression_invariants(p_u, phi_40, idx_hi, w_hi, k_target)
    assert int(np.sum(w_hi > 0.0)) <= 41


def test_martingale_unbiasedness_5000_trials() -> None:
    """Verify E[p_tilde] == p and E[p_tilde @ U] == p @ U within 3*SE across 5,000 trials."""
    rng = np.random.default_rng(202603)
    k_in, d_in, k_target = 96, 12, 24
    n_trials = 5000

    phi = rng.standard_normal((k_in, d_in))
    p = _sharp_weights(rng, k_in, scale=1.6)

    # Construct a nonlinear payoff U strictly orthogonal to [1, phi].
    m_mat = np.column_stack([np.ones(k_in, dtype=np.float64), phi])
    q_mat, _ = np.linalg.qr(m_mat, mode="reduced")
    u_raw = np.sin(2.5 * phi[:, 0]) * np.cos(1.7 * phi[:, 1]) + 0.5 * (phi[:, 2] ** 3)
    u_orth = u_raw - q_mat @ (q_mat.T @ u_raw)
    u_orth /= float(np.linalg.norm(u_orth))
    exact_u = float(p @ u_orth)

    # Also test retain_top_m=4 martingale unbiasedness in a smaller sub-sweep.
    p_acc = np.zeros(k_in, dtype=np.float64)
    p_sq = np.zeros(k_in, dtype=np.float64)
    u_draws = np.empty(n_trials, dtype=np.float64)
    max_mom_err = 0.0
    exact_mom = p @ phi

    for t in range(n_trials):
        idx, w = randomized_moment_compress_1d(p, phi, k_target, rng, box_split=False)
        mom_err = float(np.max(np.abs(w @ phi[idx] - exact_mom)))
        max_mom_err = max(max_mom_err, mom_err)
        u_draws[t] = float(w @ u_orth[idx])
        p_t = np.zeros(k_in, dtype=np.float64)
        np.add.at(p_t, idx, w)
        p_acc += p_t
        p_sq += p_t * p_t

    assert max_mom_err < 1.0e-11
    u_mean = float(np.mean(u_draws))
    u_se = float(np.std(u_draws, ddof=1)) / math.sqrt(n_trials)
    assert abs(u_mean - exact_u) < 3.0 * u_se, (
        f"E[p_tilde @ U]={u_mean:.6f} vs exact={exact_u:.6f}, 3*SE={3.0 * u_se:.6f}"
    )

    p_mean = p_acc / n_trials
    p_var = np.maximum(p_sq / n_trials - p_mean * p_mean, 0.0)
    p_se = np.sqrt(p_var / n_trials)
    z_scores = np.abs(p_mean - p) / np.maximum(p_se, 1.0e-12)
    # Across K=96 coordinates, check RMS z-score (~1.0 under exact unbiasedness) and max z < 4.5.
    assert float(np.sqrt(np.mean(z_scores * z_scores))) < 1.35
    assert float(np.max(z_scores)) < 4.5

    # Verify box_split=True orthogonal nonlinear payoff expectation & retain_top_m=6 martingale.
    u_box = np.empty(1500, dtype=np.float64)
    u_ret = np.empty(1500, dtype=np.float64)
    for t in range(1500):
        idx_b, w_b = randomized_moment_compress_1d(p, phi, k_target, rng, box_split=True)
        u_box[t] = float(w_b @ u_orth[idx_b])
        idx_r, w_r = randomized_moment_compress_1d(p, phi, 16, rng, retain_top_m=6)
        u_ret[t] = float(w_r @ u_orth[idx_r])
    box_se = float(np.std(u_box, ddof=1)) / math.sqrt(u_box.size)
    assert abs(float(np.mean(u_box)) - exact_u) < 3.0 * box_se
    ret_se = float(np.std(u_ret, ddof=1)) / math.sqrt(u_ret.size)
    assert abs(float(np.mean(u_ret)) - exact_u) < 3.0 * ret_se


def test_sequential_halving_rare_event_counterexample() -> None:
    """Deep Report #3 §2 exact counterexample: 1/64 rare event, 4 actions A, B, C, D.

    Shifted Van der Corput `64 -> 32` eliminates optimal action A ~50% of the time
    (`45%-55%` across 1,000 trials), whereas `randomized_moment_compress_1d(..., k_target=32)`
    preserving `1_E` selects optimal action A 100.0% of the time (`0 / 1,000` eliminations).
    """
    k_in, k_stage0 = 64, 32
    n_trials = 1000
    p = np.full(k_in, 1.0 / k_in, dtype=np.float64)
    phi_e = np.zeros((k_in, 1), dtype=np.float64)
    phi_e[0, 0] = 1.0  # rare event E = {world 0} with p(E) = 1/64

    # Payoff matrix U[action, world] matching V8CompressionAndBounds.lean:581-587:
    # U_A = 0.0, U_B = 0.012 - 1_E, U_C = 0.010 - 1_E, U_D = -0.020, P(E) = 1/64.
    u_mat = np.zeros((4, k_in), dtype=np.float64)
    u_mat[1, :] = 0.012
    u_mat[2, :] = 0.010
    u_mat[3, :] = -0.020
    u_mat[1, 0] -= 1.0
    u_mat[2, 0] -= 1.0

    ev_true = u_mat @ p
    assert int(np.argmax(ev_true)) == 0
    assert abs(float(ev_true[0])) < 1.0e-12
    assert abs(float(ev_true[1]) - (-29.0 / 8000.0)) < 1.0e-12
    assert abs(float(ev_true[2]) - (-45.0 / 8000.0)) < 1.0e-12
    assert abs(float(ev_true[3]) - (-0.020)) < 1.0e-12
    assert float(ev_true[0]) > float(np.max(ev_true[1:])) + 0.003

    rng_vdc = np.random.default_rng(777)
    rng_bal = np.random.default_rng(777)
    vdc_a_eliminated = 0
    bal_a_eliminated = 0
    bal_a_selected = 0

    for _ in range(n_trials):
        # Shifted Van der Corput 64 -> 32 Stage 0 (Sequential Halving keeps top 2 of 4).
        vdc_idx = _shifted_vdc_indices(k_in, k_stage0, float(rng_vdc.random()))
        vdc_scores = np.mean(u_mat[:, vdc_idx], axis=1)
        vdc_top2 = np.argsort(-vdc_scores)[:2]
        if 0 not in vdc_top2:
            vdc_a_eliminated += 1

        # Randomized moment-preserving compression 64 -> 32 preserving 1_E.
        bal_idx, bal_w = randomized_moment_compress_1d(p, phi_e, k_stage0, rng_bal)
        bal_scores = u_mat[:, bal_idx] @ bal_w
        bal_top2 = np.argsort(-bal_scores)[:2]
        if 0 not in bal_top2:
            bal_a_eliminated += 1
        if int(np.argmax(bal_scores)) == 0:
            bal_a_selected += 1

    vdc_elim_rate = vdc_a_eliminated / n_trials
    assert 0.45 <= vdc_elim_rate <= 0.55, (
        f"Expected shifted VdC elimination rate in [0.45, 0.55], got {vdc_elim_rate:.3f}"
    )
    assert bal_a_eliminated == 0, f"Balanced compression eliminated A {bal_a_eliminated} times"
    assert bal_a_selected == n_trials


def test_build_mahjong_compression_features_np() -> None:
    """Verify exact bitfield decoding, wall counts, dealin overrides, and constant pruning."""
    g_sz, k_sz = 2, 8
    worlds = np.zeros((g_sz, k_sz, 4, 37), dtype=np.uint8)
    phys = np.zeros((g_sz, k_sz, 3, 4), dtype=np.uint32)
    tok = np.zeros((g_sz, 39, 128), dtype=np.uint16)

    bf1 = _f32_to_bf16_u16(1.0)
    # Root 0: opp 1 is dealer; hero's own wait is face 4 (5m, includes red5m idx 34).
    tok[0, 36, 4] = bf1
    tok[0, 4, 16] = bf1
    # Root 1: opp 0 is dealer; hero has no own wait (col 16), falls back to effective face 33 (Chun).
    tok[1, 35, 4] = bf1
    tok[1, 33, 17] = bf1

    # Shortlist: faces [4 (5m), 33 (Chun), 10 (2p), -1 (padded/non-discard)].
    shortlist = np.array([[4, 33, 10, -1], [33, 4, 10, 22]], dtype=np.int32)

    # World k=0 on root 0: opp 1 (dealer) has legal Ron on face 4 (bit 4 in w1) + face 33 (bit 3 in w2),
    # tenpai=1, wait_live=6, dora_red=4 (Mangan+ high value).
    phys[0, 0, 1, 1] = np.uint32(1 << 4)
    phys[0, 0, 1, 2] = (
        (np.uint32(1) << np.uint32(3))  # legal_ron[33]
        | (np.uint32(1) << np.uint32(4))  # tenpai
        | (np.uint32(6) << np.uint32(16))  # wait_live = 6
        | (np.uint32(4) << np.uint32(24))  # dora_red = 4
    )
    # World k=1 on root 0: opp 0 (non-dealer) has low-value Ron on face 10, w3 tier=1.
    phys[0, 1, 0, 1] = np.uint32(1 << 10)
    phys[0, 1, 0, 2] = (
        (np.uint32(1) << np.uint32(4))
        | (np.uint32(12) << np.uint32(16))
        | (np.uint32(1) << np.uint32(24))
    )
    phys[0, 1, 0, 3] = np.uint32(1)  # max_tier=1

    # World k=2 on root 1: opp 2 has legal Ron on face 22 with dora_red=1 but w3 max_tier=3 (Mangan+).
    phys[1, 2, 2, 1] = np.uint32(1 << 22)
    phys[1, 2, 2, 2] = (np.uint32(1) << np.uint32(4)) | (np.uint32(1) << np.uint32(24))
    phys[1, 2, 2, 3] = np.uint32(3)

    # Wall counts: face 4 has 2 normal + 1 red5m (idx 34) in wall = 3, and 1 in opp0 hand -> tot=4.
    worlds[0, 0, 3, 4] = 2
    worlds[0, 0, 3, 34] = 1
    worlds[0, 0, 0, 4] = 1
    # Root 1 k=0: face 33 has 1 in wall and 1 in opp1 hand -> hero_wait_wall_frac = 0.5.
    worlds[1, 0, 3, 33] = 1
    worlds[1, 0, 1, 33] = 1

    # Full 31 features without dropping constants so we can verify every exact index.
    feats_full = build_mahjong_compression_features_np(
        worlds, phys, tok, shortlist, max_features=31, drop_constant=False
    )
    assert feats_full.shape == (g_sz, k_sz, 31)
    assert feats_full.dtype == np.float64
    assert bool(np.all((feats_full >= 0.0) & (feats_full <= 1.0)))

    # Indices: [0..3]=any_lr, [4..7]=hv_lr, [8..11]=dealer_lr, [12..14]=tenpai,
    # [15..17]=has_lr, [18..20]=dora/8, [21..23]=wait_live/12,
    # [24..27]=shortlist_wall/4, [28]=any_hv_overall, [29]=multi_tenpai/3, [30]=hero_wait_frac.
    assert feats_full[0, 0, 0] == 1.0  # any_lr(face 4)
    assert feats_full[0, 0, 1] == 1.0  # any_lr(face 33, high bit!)
    assert feats_full[0, 0, 3] == 0.0  # padded slot -1
    assert feats_full[0, 0, 4] == 1.0  # hv_lr(face 4)
    assert feats_full[0, 0, 8] == 1.0  # dealer_lr(face 4)
    assert feats_full[0, 0, 9] == 1.0  # dealer_lr(face 33)
    assert feats_full[0, 1, 2] == 1.0  # any_lr(face 10)
    assert feats_full[0, 1, 6] == 0.0  # hv_lr(face 10) is low-value
    assert feats_full[0, 1, 10] == 0.0  # opp 0 is NOT dealer on root 0
    assert feats_full[1, 2, 7] == 1.0  # hv_lr(face 22) via w3 tier==3!
    assert abs(feats_full[0, 0, 19] - 4.0 / 8.0) < 1.0e-12
    assert abs(feats_full[0, 0, 22] - 6.0 / 12.0) < 1.0e-12
    assert abs(feats_full[0, 0, 24] - 3.0 / 4.0) < 1.0e-12  # 2 normal + 1 red5m in wall
    assert feats_full[0, 0, 28] == 1.0  # any_opp_hv_ron_overall
    assert abs(feats_full[0, 0, 29] - 1.0 / 3.0) < 1.0e-12
    assert abs(feats_full[0, 0, 30] - 3.0 / 4.0) < 1.0e-12  # hero wait face 4: 3 in wall / 4 total
    assert abs(feats_full[1, 0, 30] - 0.5) < 1.0e-12  # hero effective face 33: 1 / 2

    # Constant-column pruning drops unused columns and stays <= max_features.
    feats_pruned = build_mahjong_compression_features_np(
        worlds, phys, tok, shortlist, max_features=31, drop_constant=True
    )
    assert 0 < feats_pruned.shape[2] < 31
    assert bool(np.all(np.any(np.ptp(feats_pruned, axis=1) > 1.0e-14, axis=0)))

    # Explicit dealin_pts_or_tier overrides (points [G, K, 34], tiers [G, K, 3, 34], direct [G, K, M]).
    pts_34 = np.zeros((g_sz, k_sz, 34), dtype=np.float32)
    pts_34[0, 0, 4] = 12000.0
    f_pts = build_mahjong_compression_features_np(
        worlds, phys, tok, shortlist, dealin_pts_or_tier=pts_34, drop_constant=False
    )
    assert abs(f_pts[0, 0, 4] - 12000.0 / 16000.0) < 1.0e-12

    tier_3x34 = np.zeros((g_sz, k_sz, 3, 34), dtype=np.uint8)
    tier_3x34[0, 1, 2, 10] = 2
    f_tier = build_mahjong_compression_features_np(
        worlds, phys, tok, shortlist, dealin_pts_or_tier=tier_3x34, drop_constant=False
    )
    assert abs(f_tier[0, 1, 6] - 2.0 / 3.0) < 1.0e-12


def test_compress_worlds_two_stage_np_independence_masking_and_extras() -> None:
    """Verify two-stage `192 -> 32 + 32` exactness, Stage-0/Stage-1 independence, masking, extras."""
    rng = np.random.default_rng(202604)
    g_sz, k_prop, d_in = 16, 192, 20
    worlds = rng.integers(0, 4, size=(g_sz, k_prop, 4, 37), dtype=np.uint8)
    phys = rng.integers(0, 1 << 20, size=(g_sz, k_prop, 3, 4), dtype=np.uint32)
    extra_f32 = rng.standard_normal((g_sz, k_prop, 6)).astype(np.float32)

    wv = np.ones((g_sz, k_prop), dtype=np.uint8)
    wv[1, 100:] = 0  # partially masked root
    wv[2, :] = 0  # completely invalid root
    wv[3, 12:] = 0  # small support (< 32) root

    log_w = rng.standard_normal((g_sz, k_prop)) * 1.8
    log_w[4, 0] = np.nan  # non-finite log_w masked cleanly
    phi = rng.standard_normal((g_sz, k_prop, d_in))
    phi[5, :, 5:] = phi[5, :, :5] @ rng.standard_normal((5, d_in - 5))  # rank-deficient root

    res = compress_worlds_two_stage_np(
        worlds,
        wv,
        log_w,
        phi,
        k_stage0=32,
        k_stage1=32,
        seed=9090,
        temp=1.0,
        extra_arrays=(phys, extra_f32),
    )

    assert res.idx_stage0.shape == (g_sz, 32)
    assert res.idx_stage1.shape == (g_sz, 32)
    assert res.worlds_stage0.shape == (g_sz, 32, 4, 37)
    assert res.worlds_stage1.shape == (g_sz, 32, 4, 37)
    assert res.worlds_stage0.dtype == np.uint8
    assert res.ess_frac.shape == (g_sz,)
    assert res.ess_frac.dtype == np.float32
    assert len(res.extra_stage0) == 2 and len(res.extra_stage1) == 2
    assert res.extra_stage0[0].shape == (g_sz, 32, 3, 4)
    assert res.extra_stage0[0].dtype == np.uint32
    assert res.extra_stage1[1].shape == (g_sz, 32, 6)
    assert res.extra_stage1[1].dtype == np.float32

    # Determinism check: same seed produces bit-exact outputs.
    res_dup = compress_worlds_two_stage_np(
        worlds, wv, log_w, phi, k_stage0=32, k_stage1=32, seed=9090, extra_arrays=(phys, extra_f32)
    )
    assert np.array_equal(res.idx_stage0, res_dup.idx_stage0)
    assert np.array_equal(res.w_stage0, res_dup.w_stage0)
    assert np.array_equal(res.idx_stage1, res_dup.idx_stage1)
    assert np.array_equal(res.w_stage1, res_dup.w_stage1)

    # Check all-invalid root 2 cleanly zeroed.
    assert res.ess_frac[2] == 0.0
    assert bool(np.all(res.wv_stage0[2] == 0))
    assert bool(np.all(res.w_stage0[2] == 0.0))
    assert bool(np.all(res.worlds_stage0[2] == 0))
    assert bool(np.all(res.extra_stage0[0][2] == 0))

    # Check exact moment preservation + payload gather parity on every valid root.
    diff_sets = 0
    for g in range(g_sz):
        if g == 2:
            continue
        valid_g = (wv[g] > 0) & np.isfinite(log_w[g])
        lw = np.where(valid_g, log_w[g], -1.0e30)
        ex = np.where(valid_g, np.exp(np.maximum(lw - float(np.max(lw)), -700.0)), 0.0)
        p_g = ex / float(np.sum(ex))

        for idx_s, w_s, wo_s, wv_s, ex_s in (
            (
                res.idx_stage0[g],
                res.w_stage0[g],
                res.worlds_stage0[g],
                res.wv_stage0[g],
                res.extra_stage0,
            ),
            (
                res.idx_stage1[g],
                res.w_stage1[g],
                res.worlds_stage1[g],
                res.wv_stage1[g],
                res.extra_stage1,
            ),
        ):
            _assert_compression_invariants(p_g, phi[g], idx_s, w_s, 32)
            assert bool(np.all(valid_g[idx_s[w_s > 0.0]]))
            assert bool(np.all(wv_s == 1))
            assert np.array_equal(wo_s, worlds[g, idx_s])
            assert np.array_equal(ex_s[0][g], phys[g, idx_s])
            assert np.array_equal(ex_s[1][g], extra_f32[g, idx_s])

        if g != 3:
            s0 = set(res.idx_stage0[g][res.w_stage0[g] > 0.0].tolist())
            s1 = set(res.idx_stage1[g][res.w_stage1[g] > 0.0].tolist())
            if s0 != s1:
                diff_sets += 1
    assert diff_sets == g_sz - 2, "Stage 0 and Stage 1 draws must be independent"

    # Also verify end-to-end Mahjong feature builder + two-stage compression exactness
    # (including globally collinear multi_opp_tenpai_count / 3.0 == mean(opp_is_tenpai)).
    tok_mj = np.zeros((g_sz, 39, 128), dtype=np.uint16)
    tok_mj[:, 35, 4] = _f32_to_bf16_u16(1.0)
    tok_mj[:, [0, 4, 10], 16] = _f32_to_bf16_u16(1.0)
    sl_mj = rng.integers(0, 34, size=(g_sz, 4), dtype=np.int32)
    phi_mj = build_mahjong_compression_features_np(worlds, phys, tok_mj, sl_mj)
    res_mj = compress_worlds_two_stage_np(
        worlds,
        np.ones((g_sz, k_prop), dtype=np.uint8),
        np.where(np.isfinite(log_w), log_w, 0.0),
        phi_mj,
        k_stage0=32,
        k_stage1=32,
        seed=4242,
    )
    lw_mj = np.where(np.isfinite(log_w), log_w, 0.0)
    lw_mj = lw_mj - np.max(lw_mj, axis=1, keepdims=True)
    p_mj = np.exp(np.maximum(lw_mj, -700.0))
    p_mj /= np.sum(p_mj, axis=1, keepdims=True)
    for g in range(g_sz):
        _assert_compression_invariants(
            p_mj[g], phi_mj[g], res_mj.idx_stage0[g], res_mj.w_stage0[g], 32
        )
        _assert_compression_invariants(
            p_mj[g], phi_mj[g], res_mj.idx_stage1[g], res_mj.w_stage1[g], 32
        )

    # Also verify non-divisible K (e.g. K=101, K=67) in randomized_moment_compress_batch.
    for k_odd in (67, 101):
        p_o = np.full((8, k_odd), 1.0 / k_odd, dtype=np.float64)
        phi_o = rng.standard_normal((8, k_odd, 15))
        idx_o, w_o = randomized_moment_compress_batch(p_o, phi_o, 32, seed=1234)
        for g in range(8):
            _assert_compression_invariants(p_o[g], phi_o[g], idx_o[g], w_o[g], 32)


def test_compression_speed_benchmark() -> None:
    """Benchmark `G=100` and `G=192`, `K=192 -> 32` at `D=20` and `D=31` (1D & batched)."""
    rng = np.random.default_rng(202605)
    k_in, k_target = 192, 32

    for d_in in (20, 31):
        phi_192 = rng.standard_normal((192, k_in, d_in))
        logits = rng.standard_normal((192, k_in)) * 2.0
        logits -= np.max(logits, axis=1, keepdims=True)
        p_192 = np.exp(logits)
        p_192 /= np.sum(p_192, axis=1, keepdims=True)

        # Warmup once.
        randomized_moment_compress_1d(p_192[0], phi_192[0], k_target, rng)
        randomized_moment_compress_batch(p_192[:8], phi_192[:8], k_target, seed=1)

        # 1. Single-root loop benchmark over G=100 roots (error verified outside timer).
        res_1d: list[tuple[np.ndarray, np.ndarray]] = []
        t0 = time.perf_counter()
        for g in range(100):
            res_1d.append(randomized_moment_compress_1d(p_192[g], phi_192[g], k_target, rng))
        ms_1d_100 = (time.perf_counter() - t0) * 1000.0
        max_err_1d = max(
            float(np.max(np.abs(w @ phi_192[g, idx] - p_192[g] @ phi_192[g])))
            for g, (idx, w) in enumerate(res_1d)
        )

        # 2. Batched benchmark over G=100 and G=192 roots.
        t1 = time.perf_counter()
        idx_b100, w_b100 = randomized_moment_compress_batch(
            p_192[:100], phi_192[:100], k_target, seed=11
        )
        ms_b100 = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        idx_b192, w_b192 = randomized_moment_compress_batch(p_192, phi_192, k_target, seed=22)
        ms_b192 = (time.perf_counter() - t2) * 1000.0

        g_ar = np.arange(192, dtype=np.intp)[:, None]
        mom_c = np.einsum("gk,gkd->gd", w_b192, phi_192[g_ar, idx_b192])
        mom_t = np.einsum("gk,gkd->gd", p_192, phi_192)
        max_err_b = float(np.max(np.abs(mom_c - mom_t)))

        print(
            f"[BENCH D={d_in:2d} K=192->32] "
            f"1D G=100: {ms_1d_100:.2f}ms ({ms_1d_100 / 100.0:.3f}ms/root, err={max_err_1d:.2e}) | "
            f"Batch G=100: {ms_b100:.2f}ms ({ms_b100 / 100.0:.3f}ms/root) | "
            f"Batch G=192: {ms_b192:.2f}ms ({ms_b192 / 192.0:.3f}ms/root, err={max_err_b:.2e})"
        )

        assert idx_b100.shape == (100, k_target)
        assert w_b100.shape == (100, k_target)
        assert max_err_1d < 1.0e-11
        assert max_err_b < 1.0e-11
        # Generous CI safety ceiling (still well below spec targets under load).
        assert ms_1d_100 / 100.0 < 1.5
        assert ms_b192 < 100.0


@pytest.mark.parametrize("bad_k", [0, -5])
def test_validation_errors(bad_k: int) -> None:
    """Verify clear ValueErrors on invalid arguments."""
    p = np.array([0.5, 0.5], dtype=np.float64)
    phi = np.zeros((2, 1), dtype=np.float64)
    with pytest.raises(ValueError, match="k_target"):
        randomized_moment_compress_1d(p, phi, bad_k, 0)
    with pytest.raises(ValueError, match="non-negative"):
        randomized_moment_compress_1d(np.array([-0.1, 1.1]), phi, 1, 0)
    with pytest.raises(ValueError, match="positive"):
        randomized_moment_compress_1d(np.zeros(2), phi, 1, 0)


def test_wave32a_p0_sparse_rare_event_batch_coprime_stride() -> None:
    """Wave-32A P0 regression: rare events at indices 1,2,3,5 must never be dropped."""
    # Case 1: G=64, K=192, D=4 rare events at world indices 1, 2, 3, 5 (every root).
    g_sz, k_in, d_in, k_tgt = 64, 192, 4, 32
    p = np.full((g_sz, k_in), 1.0 / k_in, dtype=np.float64)
    phi = np.zeros((g_sz, k_in, d_in), dtype=np.float64)
    for col, world_idx in enumerate((1, 2, 3, 5)):
        phi[:, world_idx, col] = 1.0

    pruned = _prune_globally_collinear_cols(phi, 1.0e-12)
    assert pruned.shape == phi.shape

    idx, w = randomized_moment_compress_batch(p, phi, k_tgt, seed=3201)
    g_ar = np.arange(g_sz, dtype=np.intp)[:, None]
    mom_comp = np.einsum("gk,gkd->gd", w, phi[g_ar, idx])
    mom_true = np.einsum("gk,gkd->gd", p, phi)
    max_err = float(np.max(np.abs(mom_comp - mom_true)))
    assert max_err < 1.0e-12, f"P0 sparse rare-event moment error {max_err:.3e}"
    for g in range(g_sz):
        _assert_compression_invariants(p[g], phi[g], idx[g], w[g], k_tgt, tol_moment=1.0e-12)

    # Case 2: G=192, K=192, D=20 (old stride=72 had gcd(72, 192)=24) + single-root rare events.
    phi_single = np.zeros((192, 192, 4), dtype=np.float64)
    for col, world_idx in enumerate((1, 2, 3, 5)):
        phi_single[0, world_idx, col] = 1.0
    assert _prune_globally_collinear_cols(phi_single, 1.0e-12).shape == phi_single.shape

    p_192 = np.full((192, 192), 1.0 / 192.0, dtype=np.float64)
    idx_s, w_s = randomized_moment_compress_batch(p_192, phi_single, k_tgt, seed=3202)
    err_s = float(np.max(np.abs(w_s[0] @ phi_single[0, idx_s[0]] - p_192[0] @ phi_single[0])))
    assert err_s < 1.0e-12


def test_wave32a_p1_mutually_exclusive_indicators_plus_continuous_feature() -> None:
    """Wave-32A P1 regression: I_1+I_2+I_3=const + small-norm continuous feature never drops rank."""
    rng = np.random.default_rng(3203)
    k_in = 36
    # 3 mutually exclusive indicators taking fractional values (1/3, 2/3) (whose [-1, 1]
    # normalization rounds to -1.0000000000000002 so ||M[1..3]|| > ||M[0]|| and naive
    # pivoted QR on M.T picked piv=[1,2,3,4,0], evicting r_4!) + small-norm continuous r_4.
    cls = np.array([0] * 6 + [1] * 15 + [2] * 15, dtype=np.int32)
    lo_f, hi_f = 1.0 / 3.0, 2.0 / 3.0
    ind1_f = np.where(cls == 0, hi_f, lo_f)
    ind2_f = np.where(cls == 1, hi_f, lo_f)
    ind3_f = np.where(cls == 2, hi_f, lo_f)
    r4 = np.zeros(k_in, dtype=np.float64)
    r4[0] = 1.0
    r4[1] = -1.0
    r4[2:] = rng.uniform(-0.08, 0.08, size=k_in - 2)
    phi_frac = np.column_stack([ind1_f, ind2_f, ind3_f, r4])
    phi_bin = np.column_stack(
        [
            (cls == 0).astype(np.float64),
            (cls == 1).astype(np.float64),
            (cls == 2).astype(np.float64),
            r4,
        ]
    )

    # Direct check on _extract_independent_rows: row 0 stays first and span(M[keep]) == span(M).
    phi_f_lo = phi_frac.min(axis=0)
    phi_f_hi = phi_frac.max(axis=0)
    phi_f_norm = (phi_frac - 0.5 * (phi_f_hi + phi_f_lo)) / (0.5 * (phi_f_hi - phi_f_lo))
    M = np.vstack([np.ones((1, k_in), dtype=np.float64), phi_f_norm.T])
    M_ind = _extract_independent_rows(M, 1.0e-12)
    assert M_ind.shape == (4, k_in)
    assert np.allclose(M_ind[0], 1.0)
    coef, _, _, _ = np.linalg.lstsq(M_ind.T, M.T, rcond=None)
    span_err = float(np.max(np.abs(M.T - M_ind.T @ coef)))
    assert span_err < 1.0e-12

    # 500 trials with k_target=4 (forces _extract_independent_rows) AND retain_top_m=2
    # on both fractional (1/3, 2/3) and binary {0, 1} mutually exclusive indicators.
    p_frac = np.empty(k_in, dtype=np.float64)
    p_frac[:2] = 1.0 / 6.0  # top-2 frozen sum = 1/3, unfrozen sum = 2/3
    p_frac[2:] = (2.0 / 3.0) / float(k_in - 2)

    for phi_case in (phi_frac, phi_bin):
        exact_mom = p_frac @ phi_case
        max_err_all = 0.0
        for trial in range(500):
            idx_a, w_a = randomized_moment_compress_1d(p_frac, phi_case, 4, rng)
            err_a = float(np.max(np.abs(w_a @ phi_case[idx_a] - exact_mom)))
            max_err_all = max(max_err_all, err_a)
            assert int(np.sum(w_a > 0.0)) <= 4

            idx_b, w_b = randomized_moment_compress_1d(p_frac, phi_case, 6, rng, retain_top_m=2)
            err_b = float(np.max(np.abs(w_b @ phi_case[idx_b] - exact_mom)))
            max_err_all = max(max_err_all, err_b)
            assert int(np.sum(w_b > 0.0)) <= 6
            if trial == 0:
                _assert_compression_invariants(p_frac, phi_case, idx_a, w_a, 4, tol_moment=1.0e-12)
                _assert_compression_invariants(p_frac, phi_case, idx_b, w_b, 6, tol_moment=1.0e-12)

        assert max_err_all < 1.0e-12, f"P1 rank-drop moment error {max_err_all:.3e}"


def test_wave32a_p2_extreme_negative_log_w_and_nonfinite_invalid_phi() -> None:
    """Wave-32A P2 regression: lw ~ -1e31 concentrates softmax; NaN in wv==0 phi is ignored."""
    rng = np.random.default_rng(3204)
    g_sz, k_prop, d_in = 4, 64, 8
    worlds = rng.integers(0, 4, size=(g_sz, k_prop, 4, 37), dtype=np.uint8)
    wv = np.ones((g_sz, k_prop), dtype=np.uint8)
    wv[:, 48:] = 0  # invalid trailing slots

    # Extreme negative finite log_w < -1e30 on valid slots; 0.0 on invalid slots.
    log_w = np.full((g_sz, k_prop), -2.0e31, dtype=np.float64)
    log_w[:, 48:] = 0.0
    # Root 0: single peak at k=3 -> must concentrate 100% weight on k=3 (not uniform!).
    log_w[0, 3] = -1.0e31
    # Root 1: 4 tied peaks at k=0..3 -> exact 0.25 each (ess_frac == 4/48).
    log_w[1, :4] = -1.0e31
    # Root 2: 24 tied peaks at -2e31 vs 23 suppressed at -3e31 + invalid NaN at k=47
    # (forces active 24 -> 16 moment compression under extreme negative log_w).
    log_w[2, :24] = -2.0e31
    log_w[2, 24:47] = -3.0e31
    log_w[2, 47] = np.nan
    # Root 3: completely invalid root with NaNs everywhere.
    wv[3, :] = 0
    log_w[3, :] = np.nan

    phi = rng.standard_normal((g_sz, k_prop, d_in))
    phi[:, 48:, :] = np.nan
    phi[2, 47, :] = np.inf
    phi[3, :, :] = np.nan

    res = compress_worlds_two_stage_np(
        worlds, wv, log_w, phi, k_stage0=16, k_stage1=16, seed=3205, temp=1.0
    )

    # Root 0 concentrates on k=3 with exact weight 1.0.
    for idx_s, w_s in ((res.idx_stage0[0], res.w_stage0[0]), (res.idx_stage1[0], res.w_stage1[0])):
        assert int(idx_s[0]) == 3
        assert abs(float(w_s[0]) - 1.0) < 1.0e-12
        assert abs(float(np.sum(w_s)) - 1.0) < 1.0e-12
    assert abs(float(res.ess_frac[0]) - 1.0 / 48.0) < 1.0e-6

    # Root 1 concentrates equally on k=0..3 (0.25 each) with exact moments.
    p_ref1 = np.zeros(k_prop, dtype=np.float64)
    p_ref1[:4] = 0.25
    phi1_clean = np.where(wv[1, :, None] > 0, phi[1], 0.0)
    for idx_s, w_s in ((res.idx_stage0[1], res.w_stage0[1]), (res.idx_stage1[1], res.w_stage1[1])):
        nz = w_s > 0.0
        assert set(idx_s[nz].tolist()) == {0, 1, 2, 3}
        assert np.allclose(w_s[nz], 0.25, atol=1.0e-12)
        mom_err = float(np.max(np.abs(w_s[nz] @ phi[1, idx_s[nz]] - p_ref1 @ phi1_clean)))
        assert mom_err < 1.0e-12
    assert abs(float(res.ess_frac[1]) - 4.0 / 48.0) < 1.0e-6

    # Root 2 concentrates on k=0..23 (1/24 each, NOT 1/47) and compresses 24 -> 16 exactly.
    p_ref2 = np.zeros(k_prop, dtype=np.float64)
    p_ref2[:24] = 1.0 / 24.0
    valid2 = (wv[2] > 0) & np.isfinite(log_w[2])
    phi2_clean = np.where(valid2[:, None], phi[2], 0.0)
    for idx_s, w_s in ((res.idx_stage0[2], res.w_stage0[2]), (res.idx_stage1[2], res.w_stage1[2])):
        _assert_compression_invariants(p_ref2, phi2_clean, idx_s, w_s, 16, tol_moment=1.0e-12)
        assert bool(np.all(idx_s[w_s > 0.0] < 24))
    assert abs(float(res.ess_frac[2]) - 24.0 / 47.0) < 1.0e-6

    # Root 3 cleanly zeroed.
    assert res.ess_frac[3] == 0.0
    assert bool(np.all(res.w_stage0[3] == 0.0))

    # Valid (wv > 0) non-finite phi must raise ValueError matching 1D validation.
    phi_bad = phi.copy()
    phi_bad[0, 5, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        compress_worlds_two_stage_np(worlds, wv, log_w, phi_bad, k_stage0=16, k_stage1=16, seed=1)
    with pytest.raises(ValueError, match="finite"):
        randomized_moment_compress_batch(
            np.full((2, 16), 1.0 / 16.0),
            np.where(np.arange(16)[None, :, None] == 0, np.inf, np.zeros((2, 16, 3))),
            8,
            seed=1,
        )


def test_wave32a_p2_small_scale_cols_and_non_divisible_k_fast_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wave-32A P2 regression: small-scale cols kept, K=191 stays on fast path without 1D fallback."""
    rng = np.random.default_rng(3206)

    # 1. Small-scale non-collinear column with span in (1e-14, 1e-12) must NEVER be dropped,
    # while an exact affine-collinear column IS dropped.
    g_s, k_s = 16, 96
    phi_sc = np.empty((g_s, k_s, 4), dtype=np.float64)
    phi_sc[:, :, 0] = rng.standard_normal((g_s, k_s))
    phi_sc[:, :, 1] = 2.5 * phi_sc[:, :, 0] - 1.25  # globally affine-collinear with col 0
    phi_sc[:, :, 2] = rng.uniform(-1.0e-13, 1.0e-13, size=(g_s, k_s))  # span ~ 2e-13
    phi_sc[:, :, 3] = rng.uniform(0.0, 5.0e-14, size=(g_s, k_s))  # span ~ 5e-14 > 1e-14
    pruned_sc = _prune_globally_collinear_cols(phi_sc, 1.0e-12)
    assert pruned_sc.shape == (g_s, k_s, 3)

    p_sc = np.full((g_s, k_s), 1.0 / k_s, dtype=np.float64)
    idx_sc, w_sc = randomized_moment_compress_batch(p_sc, phi_sc, 32, seed=3207)
    for g in range(g_s):
        _assert_compression_invariants(
            p_sc[g], phi_sc[g], idx_sc[g], w_sc[g], 32, tol_moment=1.0e-12
        )
        for col in (2, 3):
            col_err = abs(float(w_sc[g] @ phi_sc[g, idx_sc[g], col] - p_sc[g] @ phi_sc[g, :, col]))
            assert col_err < 1.0e-23

    # 2. Non-divisible K=191 -> 32 stays on vectorized batch fast path through Round 2 (0 1D fallbacks).
    import hydra3_v8.balanced_compress as bc_mod

    fallback_calls = 0
    orig_1d = bc_mod.randomized_moment_compress_1d

    def _counting_1d(*args: object, **kwargs: object) -> tuple[np.ndarray, np.ndarray]:
        nonlocal fallback_calls
        fallback_calls += 1
        return orig_1d(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(bc_mod, "randomized_moment_compress_1d", _counting_1d)
    g_k, k_odd, d_k, k_tgt = 16, 191, 20, 32
    p_odd = np.full((g_k, k_odd), 1.0 / k_odd, dtype=np.float64)
    phi_odd = rng.standard_normal((g_k, k_odd, d_k))
    idx_f, w_f, ok_f = _compress_batch_tree_fast(
        p_odd, phi_odd, k_tgt, np.random.default_rng(3208), 1.0e-12
    )
    assert bool(np.all(ok_f))
    assert fallback_calls == 0, f"Expected 0 Round-2 1D fallbacks on K=191, got {fallback_calls}"
    for g in range(g_k):
        _assert_compression_invariants(
            p_odd[g], phi_odd[g], idx_f[g], w_f[g], k_tgt, tol_moment=1.0e-12
        )


def _skewed_infonce_p_with_heavy_world(
    rng: np.random.Generator,
    k_in: int = 192,
    p0: float = 0.25,
    target_ess: float = 13.7,
) -> np.ndarray:
    """Construct `[K]` skewed InfoNCE-like weights with exact `p[0] = p0` and `ESS ≈ target_ess`."""
    z = rng.standard_normal(k_in - 1)
    lo, hi = 0.0, 5.0
    target_sum_sq = (1.0 / target_ess) - p0 * p0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        logits = mid * z
        logits -= float(np.max(logits))
        q = np.exp(logits)
        q *= (1.0 - p0) / float(np.sum(q))
        if float(np.sum(q * q)) < target_sum_sq:
            lo = mid
        else:
            hi = mid
    logits = 0.5 * (lo + hi) * z
    logits -= float(np.max(logits))
    q = np.exp(logits)
    q *= (1.0 - p0) / float(np.sum(q))
    p = np.empty(k_in, dtype=np.float64)
    p[0] = p0
    p[1:] = q
    p /= float(np.sum(p))
    return p


def test_wave38b_quiet_turn_ess_recovery_and_heavy_world_splitting() -> None:
    """Test A: quiet (`r_eff=1`) & light-threat (`r_eff=6`) ESS recovery + heavy-world splitting."""
    rng = np.random.default_rng(3801)
    k_in, k_tgt = 192, 32
    p = _skewed_infonce_p_with_heavy_world(rng, k_in=k_in, p0=0.25, target_ess=13.7)
    ess_192 = 1.0 / float(np.sum(p * p))
    assert abs(ess_192 - 13.7) < 0.05
    assert abs(float(p[0]) - 0.25) < 1.0e-12

    inv_k = 1.0 / float(k_tgt)

    # 1. r_eff = 1 (quiet turn: both D=0 and constant-column D=6).
    for phi_q in (np.empty((k_in, 0), dtype=np.float64), np.full((k_in, 6), 3.0, dtype=np.float64)):
        idx_new, w_new = randomized_moment_compress_1d(p, phi_q, k_tgt, rng, box_split=True)
        _assert_compression_invariants(p, phi_q, idx_new, w_new, k_tgt, tol_moment=1.0e-12)
        ess_new = 1.0 / float(np.sum(w_new * w_new))
        assert abs(ess_new - float(k_tgt)) < 1.0e-12, f"Expected ESS==32.0, got {ess_new:.4f}"
        p0_mask = (idx_new == 0) & (w_new > 0.0)
        assert int(np.sum(p0_mask)) >= 7
        assert bool(np.all(w_new[p0_mask] <= inv_k + 1.0e-12))

        idx_old, w_old = randomized_moment_compress_1d(p, phi_q, k_tgt, rng, box_split=False)
        ess_old = 1.0 / float(np.sum(w_old * w_old))
        assert ess_old < 12.0, f"Expected legacy ESS < 12, got {ess_old:.2f}"
        # Legacy unbounded Cube never splits heavy worlds (at most 1 slot, can even drop p_0!).
        assert int(np.sum((idx_old == 0) & (w_old > 0.0))) <= 1

    # Also verify batched r_eff = 1 (vectorized pivotal sampling).
    p_b = np.broadcast_to(p, (16, k_in)).copy()
    phi_q_b = np.zeros((16, k_in, 4), dtype=np.float64)
    idx_qb, w_qb = randomized_moment_compress_batch(p_b, phi_q_b, k_tgt, seed=3802, box_split=True)
    for g in range(16):
        ess_g = 1.0 / float(np.sum(w_qb[g] * w_qb[g]))
        assert abs(ess_g - float(k_tgt)) < 1.0e-12
        p0_g = (idx_qb[g] == 0) & (w_qb[g] > 0.0)
        assert int(np.sum(p0_g)) >= 7
        assert bool(np.all(w_qb[g, p0_g] <= inv_k + 1.0e-12))

    # 2. r_eff = 6 (light threat: D=5 full rank AND rank-6 embedded in D=18 collinear cols).
    phi_5 = rng.standard_normal((k_in, 5))
    phi_18_rank6 = np.column_stack([phi_5, phi_5 @ rng.standard_normal((5, 13)) + 2.0])
    for phi_lt in (phi_5, phi_18_rank6):
        ess_old_list: list[float] = []
        for _ in range(12):
            idx_new, w_new = randomized_moment_compress_1d(p, phi_lt, k_tgt, rng, box_split=True)
            _assert_compression_invariants(p, phi_lt, idx_new, w_new, k_tgt, tol_moment=1.0e-12)
            ess_new = 1.0 / float(np.sum(w_new * w_new))
            assert ess_new >= 24.0, f"Expected box_split ESS >= 24.0, got {ess_new:.2f}"
            p0_mask = (idx_new == 0) & (w_new > 0.0)
            assert int(np.sum(p0_mask)) >= 7
            assert bool(np.all(w_new[p0_mask] <= inv_k + 1.0e-12))

            idx_old, w_old = randomized_moment_compress_1d(p, phi_lt, k_tgt, rng, box_split=False)
            ess_old_list.append(1.0 / float(np.sum(w_old * w_old)))
            assert int(np.sum((idx_old == 0) & (w_old > 0.0))) <= 1
        assert float(np.mean(ess_old_list)) < 12.0

    # Batched r_eff = 6 verification.
    phi_5_b = np.broadcast_to(phi_5, (16, k_in, 5)).copy()
    idx_ltb, w_ltb = randomized_moment_compress_batch(
        p_b, phi_5_b, k_tgt, seed=3803, box_split=True
    )
    for g in range(16):
        _assert_compression_invariants(p, phi_5, idx_ltb[g], w_ltb[g], k_tgt, tol_moment=1.0e-12)
        ess_g = 1.0 / float(np.sum(w_ltb[g] * w_ltb[g]))
        assert ess_g >= 24.0
        p0_g = (idx_ltb[g] == 0) & (w_ltb[g] > 0.0)
        assert int(np.sum(p0_g)) >= 7
        assert bool(np.all(w_ltb[g, p0_g] <= inv_k + 1.0e-12))


def test_wave38b_exact_pathwise_moments_across_ranks() -> None:
    """Test B: exact pathwise moment preservation < 1e-12 and slots <= k_target for r_eff in {1,4,12,24,31}."""
    rng = np.random.default_rng(3804)
    k_in, k_tgt = 192, 32

    for r_eff in (1, 4, 12, 24, 31):
        d_in = r_eff - 1
        phi = (
            rng.standard_normal((k_in, d_in)) if d_in > 0 else np.empty((k_in, 0), dtype=np.float64)
        )
        # Test uniform, skewed Case A (`m_tot < cap`), and super-skewed Case B (`m_tot >= cap`).
        p_cases = (
            np.full(k_in, 1.0 / k_in, dtype=np.float64),
            _skewed_infonce_p_with_heavy_world(rng, k_in=k_in, p0=0.20, target_ess=18.0),
            _sharp_weights(rng, k_in, scale=3.2),
        )
        for p in p_cases:
            for _ in range(4):
                idx, w = randomized_moment_compress_1d(p, phi, k_tgt, rng, box_split=True)
                _assert_compression_invariants(p, phi, idx, w, k_tgt, tol_moment=1.0e-12)
                assert int(np.sum(w > 0.0)) <= k_tgt

        # Also verify batch path for this exact r_eff.
        g_b = 12
        p_b = np.stack(
            [p_cases[g % len(p_cases)] for g in range(g_b)],
            axis=0,
        )
        phi_b = rng.standard_normal((g_b, k_in, d_in)) if d_in > 0 else np.empty((g_b, k_in, 0))
        idx_b, w_b = randomized_moment_compress_batch(p_b, phi_b, k_tgt, seed=3810 + r_eff)
        for g in range(g_b):
            _assert_compression_invariants(
                p_b[g], phi_b[g], idx_b[g], w_b[g], k_tgt, tol_moment=1.0e-12
            )
            assert int(np.sum(w_b[g] > 0.0)) <= k_tgt

    # Heterogeneous batch mixing r_eff in {1, 4, 12, 24, 31} in a single batch call.
    r_mix = (1, 4, 12, 24, 31)
    g_mix = 25
    phi_mix = np.zeros((g_mix, k_in, 30), dtype=np.float64)
    p_mix = np.empty((g_mix, k_in), dtype=np.float64)
    for g in range(g_mix):
        rg = r_mix[g % len(r_mix)]
        if rg > 1:
            phi_mix[g, :, : rg - 1] = rng.standard_normal((k_in, rg - 1))
        p_mix[g] = _sharp_weights(rng, k_in, scale=2.0) if g % 2 == 0 else np.full(k_in, 1.0 / k_in)
    idx_m, w_m = randomized_moment_compress_batch(p_mix, phi_mix, k_tgt, seed=3850, box_split=True)
    for g in range(g_mix):
        _assert_compression_invariants(
            p_mix[g], phi_mix[g], idx_m[g], w_m[g], k_tgt, tol_moment=1.0e-12
        )
        assert int(np.sum(w_m[g] > 0.0)) <= k_tgt


def test_wave38b_box_split_martingale_unbiasedness_4000_trials() -> None:
    """Test C: exact martingale unbiasedness across 4,000 draws (heavy split + rare tail worlds)."""
    rng = np.random.default_rng(3805)
    k_in, d_in, k_tgt = 64, 5, 32
    n_trials = 4000

    phi = rng.standard_normal((k_in, d_in))
    # Mix heavy fractional split worlds (`p0=0.23`, `p1=0.085`), exact-integer world (`p2=0.125`),
    # moderate interior worlds, and rare tail worlds (`p61=1/64`, `p62=0.008`, `p63=0.005`).
    p = np.empty(k_in, dtype=np.float64)
    p[0] = 0.23
    p[1] = 0.085
    p[2] = 0.125
    p[61] = 1.0 / 64.0
    p[62] = 0.008
    p[63] = 0.005
    p[3:61] = (1.0 - float(p[0] + p[1] + p[2] + p[61] + p[62] + p[63])) / 58.0
    p /= float(np.sum(p))

    m_mat = np.column_stack([np.ones(k_in, dtype=np.float64), phi])
    q_mat, _ = np.linalg.qr(m_mat, mode="reduced")
    u_raw = np.sin(2.1 * phi[:, 0]) * np.cos(1.9 * phi[:, 1]) + 0.4 * (phi[:, 2] ** 3)
    u_orth = u_raw - q_mat @ (q_mat.T @ u_raw)
    u_orth /= float(np.linalg.norm(u_orth))
    exact_u = float(p @ u_orth)
    exact_mom = p @ phi

    # 1. 1D box_split=True across 4,000 independent draws via np.bincount.
    p_acc = np.zeros(k_in, dtype=np.float64)
    p_sq = np.zeros(k_in, dtype=np.float64)
    u_draws = np.empty(n_trials, dtype=np.float64)
    max_mom_err = 0.0
    for t in range(n_trials):
        idx, w = randomized_moment_compress_1d(p, phi, k_tgt, rng, box_split=True)
        max_mom_err = max(max_mom_err, float(np.max(np.abs(w @ phi[idx] - exact_mom))))
        u_draws[t] = float(w @ u_orth[idx])
        p_t = np.bincount(idx, weights=w, minlength=k_in)
        p_acc += p_t
        p_sq += p_t * p_t

    assert max_mom_err < 1.0e-12
    u_se = float(np.std(u_draws, ddof=1)) / math.sqrt(n_trials)
    assert abs(float(np.mean(u_draws)) - exact_u) < 3.5 * u_se

    p_mean = p_acc / n_trials
    p_var = np.maximum(p_sq / n_trials - p_mean * p_mean, 0.0)
    p_se = np.sqrt(p_var / n_trials)
    err_vec = np.abs(p_mean - p)
    assert bool(np.all(err_vec < 4.0 * p_se + 1.0e-13)), (
        f"1D unbiasedness exceeded 4*SE: max ratio {float(np.max(err_vec / np.maximum(p_se, 1e-13))):.2f}"
    )

    # 2. Batched box_split=True across 4,000 independent draws (both r_eff=6 and r_eff=1).
    for d_test in (d_in, 0):
        phi_t = phi if d_test > 0 else np.empty((k_in, 0), dtype=np.float64)
        p_b = np.broadcast_to(p, (2000, k_in)).copy()
        phi_b = np.broadcast_to(phi_t, (2000, k_in, d_test)).copy()
        acc_b = np.zeros(k_in, dtype=np.float64)
        sq_b = np.zeros(k_in, dtype=np.float64)
        for rep in range(2):
            idx_b, w_b = randomized_moment_compress_batch(
                p_b, phi_b, k_tgt, seed=3860 + 10 * d_test + rep, box_split=True
            )
            for g in range(2000):
                p_t = np.bincount(idx_b[g], weights=w_b[g], minlength=k_in)
                acc_b += p_t
                sq_b += p_t * p_t
        pm_b = acc_b / n_trials
        pse_b = np.sqrt(np.maximum(sq_b / n_trials - pm_b * pm_b, 0.0) / n_trials)
        assert bool(np.all(np.abs(pm_b - p) < 4.0 * pse_b + 1.0e-13)), (
            f"Batch D={d_test} unbiasedness exceeded 4*SE"
        )


def test_wave38b_rare_ron_survival_and_two_stage_latency() -> None:
    """Test D: 1,000/1,000 rare 1/64 Ron survival + high ESS + G=64 192->32+32 < 0.5 ms/root."""
    # Part 1: SeqHalving rare 1/64 event counterexample with box_split=True.
    k_in, k_stage0 = 64, 32
    n_trials = 1000
    p = np.full(k_in, 1.0 / k_in, dtype=np.float64)
    phi_e = np.zeros((k_in, 1), dtype=np.float64)
    phi_e[0, 0] = 1.0

    u_mat = np.zeros((4, k_in), dtype=np.float64)
    u_mat[1, :] = 0.012
    u_mat[2, :] = 0.010
    u_mat[3, :] = -0.020
    u_mat[1, 0] -= 1.0
    u_mat[2, 0] -= 1.0

    rng = np.random.default_rng(3806)
    a_selected = 0
    ess_vals = np.empty(n_trials, dtype=np.float64)
    for t in range(n_trials):
        idx, w = randomized_moment_compress_1d(p, phi_e, k_stage0, rng, box_split=True)
        w0 = float(np.sum(w[idx == 0]))
        assert abs(w0 - 1.0 / 64.0) < 1.0e-13
        scores = u_mat[:, idx] @ w
        if int(np.argmax(scores)) == 0:
            a_selected += 1
        ess_vals[t] = 1.0 / float(np.sum(w * w))
    assert a_selected == n_trials
    assert float(np.mean(ess_vals)) > 30.0

    # Part 2: Benchmark G=64, K=192 -> 32+32 latency (< 0.5 ms/root) across r_eff={1, 6, 12}.
    g_sz, k_prop = 64, 192
    worlds = rng.integers(0, 4, size=(g_sz, k_prop, 4, 37), dtype=np.uint8)
    wv = np.ones((g_sz, k_prop), dtype=np.uint8)
    log_w = rng.standard_normal((g_sz, k_prop)) * 2.1
    p_true = np.exp(log_w - np.max(log_w, axis=1, keepdims=True))
    p_true /= np.sum(p_true, axis=1, keepdims=True)
    g_ar = np.arange(g_sz, dtype=np.intp)[:, None]

    for r_eff in (1, 6, 12):
        d_in = r_eff - 1
        phi_b = (
            rng.standard_normal((g_sz, k_prop, d_in))
            if d_in > 0
            else np.empty((g_sz, k_prop, 0), dtype=np.float64)
        )
        # Warmup once.
        res = compress_worlds_two_stage_np(
            worlds, wv, log_w, phi_b, k_stage0=32, k_stage1=32, seed=1
        )
        t0 = time.perf_counter()
        n_rep = 5
        for rep in range(n_rep):
            res = compress_worlds_two_stage_np(
                worlds, wv, log_w, phi_b, k_stage0=32, k_stage1=32, seed=3890 + rep
            )
        ms_total = (time.perf_counter() - t0) * 1000.0 / float(n_rep)
        ms_per_root = ms_total / float(g_sz)
        mean_ess = float(np.mean(1.0 / np.sum(res.w_stage0 * res.w_stage0, axis=1)))
        if d_in > 0:
            err0 = float(
                np.max(
                    np.abs(
                        np.einsum("gk,gkd->gd", res.w_stage0, phi_b[g_ar, res.idx_stage0])
                        - np.einsum("gk,gkd->gd", p_true, phi_b)
                    )
                )
            )
            err1 = float(
                np.max(
                    np.abs(
                        np.einsum("gk,gkd->gd", res.w_stage1, phi_b[g_ar, res.idx_stage1])
                        - np.einsum("gk,gkd->gd", p_true, phi_b)
                    )
                )
            )
            max_err = max(err0, err1)
        else:
            max_err = 0.0
        print(
            f"[BENCH Wave-38B G=64 K=192->32+32 r_eff={r_eff:2d}] "
            f"{ms_total:.2f}ms ({ms_per_root:.3f}ms/root, ESS={mean_ess:.2f}/32, err={max_err:.2e})"
        )
        assert max_err < 1.0e-12
        assert ms_per_root < 0.5, f"r_eff={r_eff}: {ms_per_root:.3f}ms/root >= 0.5ms/root"


def test_wave44b_box_flight_window_cap_ones_and_chunk_boundary_support() -> None:
    """Wave-44B P0: window `_refactor_window` strictly obeys `cap_ones`, no chunk support overflow."""
    # 1. Direct window counterexample: on step 0, a small pivot (2^-16) forces `_refactor_window()`
    # when 3 window items hit 1.0 simultaneously and 0 fractional items remain in the local window.
    # Pre-fix, the local `not any(is_f)` shortcut appended all 3 ones, violating `cap_ones=1`.
    m_b = np.array(
        [
            [1.0, 1.0, 1.0, 1.0, 1.0],
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    eps = 2.0**-16
    t6 = np.array([-1.0, -1.0, 1.0, 2.0 - eps, eps], dtype=np.float64)
    t5 = np.full(5, 0.2, dtype=np.float64)
    m_sub = np.column_stack([m_b, m_b @ t5, m_b @ t6])
    a_step = 0.25 - 2.0e-16
    u_init = np.array(
        [
            0.75 - 1.0e-16,
            0.75 - 1.0e-16,
            0.25 + 1.0e-16,
            (2.0 - eps) * 0.25 + 2.0e-16,
            eps * a_step,
            0.0,
            0.75,
        ],
        dtype=np.float64,
    )
    u_work = u_init.copy()
    ones_loc, surv = _box_flight_tableau_window_1d(
        m_sub, np.arange(7, dtype=np.intp), u_work, 1, np.random.default_rng(2), 1.0e-12
    )
    assert len(ones_loc) == 1
    assert int(surv.size) == 2
    assert bool(np.all(u_work[surv] >= 1.0 - 1.0e-12))
    u_after = np.zeros(7, dtype=np.float64)
    u_after[ones_loc] = 1.0
    u_after[surv] = u_work[surv]
    assert float(np.max(np.abs(m_sub @ u_after - m_sub @ u_init))) < 1.0e-12

    # 2. End-to-end 1D & Batch chunk-boundary `k_target=64` regression: chunk 0 hits the exact
    # `_refactor_window` 3-ones state with `cap_need=1` while chunk 1+ still hold fractional mass.
    t_s0 = np.array([0.5, 0.5, 0.0, 0.25, -0.25], dtype=np.float64)
    beta0 = 0.8
    u_basis = np.array(
        [
            0.75 - 1.0e-16 - 0.5 * beta0,
            0.75 - 1.0e-16 - 0.5 * beta0,
            0.25 + 1.0e-16,
            (2.0 - eps) * 0.25 + 2.0e-16 - 0.25 * beta0,
            0.25 * beta0 + eps * a_step,
        ],
        dtype=np.float64,
    )
    u_win = np.concatenate([u_basis, [beta0, 0.75]])
    rem_mass = 6.0 - float(np.sum(u_win))
    n_tail = 80
    u_all = np.concatenate([[58.0], u_win, np.full(n_tail, rem_mass / n_tail, dtype=np.float64)])
    p = u_all / 64.0

    rng_phi = np.random.default_rng(4401)
    m_tail = np.vstack([np.ones(n_tail), rng_phi.uniform(0.0, 1.0, size=(4, n_tail))])
    m_0 = np.array([[1.0], [0.25], [0.25], [0.25], [0.25]], dtype=np.float64)
    m_full = np.column_stack([m_0, m_b, m_b @ t_s0, m_b @ t6, m_tail])
    phi = m_full[1:, :].T

    for seed in range(20):
        idx_1d, w_1d = randomized_moment_compress_1d(
            p, phi, 64, np.random.default_rng(seed), box_split=True
        )
        _assert_compression_invariants(p, phi, idx_1d, w_1d, 64, tol_moment=1.0e-11)

    p_batch = np.broadcast_to(p, (8, int(p.size))).copy()
    phi_batch = np.broadcast_to(phi, (8, int(p.size), 4)).copy()
    idx_b, w_b = randomized_moment_compress_batch(p_batch, phi_batch, 64, seed=4401, box_split=True)
    for g in range(8):
        _assert_compression_invariants(p, phi, idx_b[g], w_b[g], 64, tol_moment=1.0e-11)


def test_wave44b_peeled_root_inf_tableau_no_nan(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave-44B P1: peeled root with `t_j = +-inf` must not poison `u_B` or `p_B` with NaN."""
    import hydra3_v8.balanced_compress as bc_mod

    # Disable tiny-pivot peel on step 1 so a 1e-302 pivot literally overflows step 2 `t_j` to +-inf
    # on root 0 while root 1 stays live and executes `u_B[step_live]` / `p_B[live_ok]`.
    monkeypatch.setattr(bc_mod, "_PIVOT_REL_TOL", 0.0)

    m_b = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    t_piv = np.array([5000.0, -4999.0, 1.0e-302], dtype=np.float64)
    t_inf = np.array([-5000.0, 1.0, 5000.0], dtype=np.float64)

    # 1. `_batch_box_flight_np`: step 0 zeros `u_B[0, 2]`, step 1 pivots on 1e-302 -> step 2 +-inf.
    m_bf = np.zeros((2, 6, 3), dtype=np.float64)
    m_bf[0, :3, :] = m_b.T
    m_bf[0, 3, :] = m_b @ np.array([-0.25, 0.0, 1.25], dtype=np.float64)
    m_bf[0, 4, :] = m_b @ t_piv
    m_bf[0, 5, :] = m_b @ t_inf
    u_bf = np.zeros((2, 6), dtype=np.float64)
    u_bf[0] = [0.5, 0.5, 0.25, 0.8, 0.15, 0.10]

    rng = np.random.default_rng(4402)
    m_bf[1, :, 0] = 1.0
    m_bf[1, :, 1:] = rng.uniform(0.0, 1.0, size=(6, 2))
    u_bf[1] = [0.5, 0.45, 0.4, 0.3, 0.2, 0.15]
    cap_ones = np.array([3, 3], dtype=np.intp)

    for seed in range(4):
        o_idx, o_cnt, rem_u, ok = _batch_box_flight_np(
            m_bf, u_bf, cap_ones, np.random.default_rng(seed), 1.0e-305
        )
        assert bool(np.all(ok))
        assert bool(np.all(np.isfinite(rem_u)))
        for g in range(2):
            u_tot = rem_u[g].copy()
            for idx in o_idx[g, : int(o_cnt[g])]:
                u_tot[idx] += 1.0
            assert float(np.max(np.abs(u_tot @ m_bf[g] - u_bf[g] @ m_bf[g]))) < 1.0e-11

    # 2. `_batch_reduce_groups_np`: step 0 zeros `p_B[0, 2]`, step 1 pivots on 1e-302 -> step 2 +-inf.
    m_rg = np.zeros((2, 6, 3), dtype=np.float64)
    m_rg[0, :3, :] = m_b.T
    m_rg[0, 3, :] = m_b @ t_inf
    m_rg[0, 4, :] = m_b @ t_piv
    m_rg[0, 5, :] = m_b @ np.array([4.75, 0.0, -3.75], dtype=np.float64)
    p_rg = np.zeros((2, 6), dtype=np.float64)
    p_rg[0] = [0.40, 0.30, 0.15, 0.06, 0.05, 0.04]
    m_rg[1] = m_bf[1]
    p_rg[1] = np.full(6, 1.0 / 6.0, dtype=np.float64)

    for seed in range(6):
        idx_res, w_res, ok_res = _batch_reduce_groups_np(
            m_rg, p_rg, 3, np.random.default_rng(seed), 1.0e-305
        )
        assert bool(np.all(ok_res))
        assert bool(np.all(np.isfinite(w_res)))
        for g in range(2):
            assert abs(float(np.sum(w_res[g])) - 1.0) < 1.0e-12
            assert (
                float(np.max(np.abs(w_res[g] @ m_rg[g, idx_res[g]] - p_rg[g] @ m_rg[g]))) < 1.0e-11
            )


def test_wave44b_step3_short_cap_ones_cnt_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave-44B P1: Step 3 routes `ones_cnt < cap` roots through 1D core, never reading zero slots."""
    import hydra3_v8.balanced_compress as bc_mod

    rng = np.random.default_rng(4403)
    b_sz, k_in, k_tgt = 4, 48, 16
    p_b = np.full((b_sz, k_in), 1.0 / k_in, dtype=np.float64)
    # Place distinctive feature spike at index 0 so reading uninitialized `ones_total[0, nc:cap]=0`
    # would immediately blow up moment error and `sum(w)`.
    orig_flight = bc_mod._batch_box_flight_np

    def _short_cap_flight(
        M_b: np.ndarray,
        u_frac: np.ndarray,
        cap_ones: np.ndarray,
        rng_arg: np.random.Generator,
        tol: float,
        *,
        r_per_root: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # Force root 0 to finish flight early with `f_cnt < cap_ones[0]` and all mass in `rem_u`.
        cap_mod = cap_ones.copy()
        cap_mod[0] = max(0, int(cap_ones[0]) - 4)
        return orig_flight(M_b, u_frac, cap_mod, rng_arg, tol, r_per_root=r_per_root)

    monkeypatch.setattr(bc_mod, "_batch_box_flight_np", _short_cap_flight)

    # 1. `_compress_batch_box_split_same_r` (shared rank r=4, cap=12; root 0 has ones_cnt=8 < 12).
    phi_same = rng.standard_normal((b_sz, k_in, 3))
    phi_same[:, 0, :] = 10.0
    m_same = np.empty((b_sz, k_in, 4), dtype=np.float64)
    m_same[:, :, 0] = 1.0
    m_same[:, :, 1:] = phi_same
    idx_s, w_s, ok_s = _compress_batch_box_split_same_r(
        p_b, m_same, k_tgt, np.random.default_rng(4403), 1.0e-12
    )
    assert bool(np.all(ok_s))
    for g in range(b_sz):
        _assert_compression_invariants(
            p_b[g], phi_same[g], idx_s[g], w_s[g], k_tgt, tol_moment=1.0e-11
        )

    # 2. `_compress_batch_box_split_hetero_band` (ranks [3, 4, 5, 6]; root 0 has ones_cnt < cap_vec[0]).
    r_list = [3, 4, 5, 6]
    m_list: list[np.ndarray] = []
    phi_het: list[np.ndarray] = []
    for rb in r_list:
        ph = rng.standard_normal((k_in, rb - 1))
        ph[0, :] = 10.0
        phi_het.append(ph)
        mg = np.vstack([np.ones(k_in, dtype=np.float64), ph.T])
        m_list.append(mg)
    idx_h, w_h, ok_h = _compress_batch_box_split_hetero_band(
        p_b, m_list, k_tgt, np.random.default_rng(4404), 1.0e-12
    )
    assert bool(np.all(ok_h))
    for g in range(b_sz):
        _assert_compression_invariants(
            p_b[g], phi_het[g], idx_h[g], w_h[g], k_tgt, tol_moment=1.0e-11
        )


def test_wave44b_large_span_collinear_feature_moment_preservation() -> None:
    """Wave-44B P2: large-span (1e6) features with 5e-7 perturbation are not dropped, err < 1e-11."""
    rng = np.random.default_rng(4405)
    g_sz, k_in, k_tgt = 16, 96, 32

    # Root 0 establishes global col_span ~ 1e6; roots 1..15 carry independent 5e-7 signal in col 1.
    # Pre-fix, `max_res <= 1e-12 * 1e6 = 1e-6` falsely dropped col 1, causing ~1e-7 moment error.
    phi = np.zeros((g_sz, k_in, 2), dtype=np.float64)
    base_hi = rng.uniform(-5.0e5, 5.0e5, size=k_in)
    phi[0, :, 0] = base_hi
    phi[0, :, 1] = base_hi
    phi[1:, :, 1] = rng.uniform(-5.0e-7, 5.0e-7, size=(g_sz - 1, k_in))

    pruned = _prune_globally_collinear_cols(phi, 1.0e-12)
    assert pruned.shape == (g_sz, k_in, 2)

    p = np.full((g_sz, k_in), 1.0 / k_in, dtype=np.float64)
    idx, w = randomized_moment_compress_batch(p, phi, k_tgt, seed=4405)
    for g in range(g_sz):
        _assert_compression_invariants(p[g], phi[g], idx[g], w[g], k_tgt, tol_moment=1.0e-11)
        if g >= 1:
            col1_err = abs(float(w[g] @ phi[g, idx[g], 1] - p[g] @ phi[g, :, 1]))
            assert col1_err < 1.0e-18


def _pack_w3_mean_bp(mean_bp: int) -> np.uint32:
    bp10 = min(max(int(mean_bp), 0) // 10, 0x3FF)
    tier = 0 if mean_bp <= 0 else (1 if mean_bp < 800 else (2 if mean_bp < 2000 else 3))
    return np.uint32(tier | (tier << 2) | (bp10 << 4) | (bp10 << 14) | (1 << 24))


def test_report6_thm113_rank_cap_500_trials_and_heavy_world_bypass() -> None:
    """Breakthrough #7 / Lean Theorem #113: 550 trials across r in {1,2,4,6,10} + heavy-world bypass."""
    rng = np.random.default_rng(6001)
    k_tgt = 32
    ranks = (1, 2, 4, 6, 10)
    trials_per_rank = 110  # 550 deterministic randomized trials

    for r_nom in ranks:
        d_nom = r_nom - 1
        for trial in range(trials_per_rank):
            mode = trial % 5
            if mode == 0:
                # Dense sharp InfoNCE-like weights (K=192).
                k_in = 192
                p = _sharp_weights(rng, k_in, scale=2.2)
                phi = rng.standard_normal((k_in, d_nom)) if d_nom > 0 else np.empty((k_in, 0))
                r_expected = r_nom
            elif mode == 1:
                # Sparse heavy-world bypass test: n_act <= k_tgt with p_0 = 0.91!
                k_in = 192 if trial % 2 == 0 else 12
                n_act = min(k_in, int(rng.choice([1, 2, 4, 10, 12, 32])))
                p = np.zeros(k_in, dtype=np.float64)
                if n_act == 1:
                    p[0] = 1.0
                else:
                    p[0] = 0.91
                    tail = rng.uniform(0.1, 1.0, size=n_act - 1)
                    p[1:n_act] = 0.09 * (tail / float(np.sum(tail)))
                phi = rng.standard_normal((k_in, d_nom)) if d_nom > 0 else np.empty((k_in, 0))
                r_expected = min(r_nom, n_act)
            elif mode == 2:
                # Rank-deficient constraints: embed true rank r_true <= r_nom inside extra collinear cols.
                k_in = 192
                p = _skewed_infonce_p_with_heavy_world(rng, k_in=k_in, p0=0.45, target_ess=4.5)
                r_true = max(1, r_nom // 2)
                d_true = r_true - 1
                if d_true > 0:
                    base = rng.standard_normal((k_in, d_true))
                    extra = base @ rng.standard_normal((d_true, max(2, d_nom))) + 1.5
                    phi = np.column_stack([base, extra])
                else:
                    phi = np.full((k_in, max(2, d_nom)), 2.5, dtype=np.float64)
                r_expected = r_true
            elif mode == 3:
                # Near-boundary rare event p_rare = 0.001 with exact indicator 1_{rare} + heavy world.
                k_in = 128
                p = np.empty(k_in, dtype=np.float64)
                p[0] = 0.001
                p[1] = 0.55
                p[2:] = (1.0 - 0.551) / float(k_in - 2)
                if d_nom > 0:
                    phi = rng.standard_normal((k_in, d_nom))
                    phi[:, 0] = 0.0
                    phi[0, 0] = 1.0
                else:
                    phi = np.empty((k_in, 0), dtype=np.float64)
                r_expected = r_nom
            else:
                # Uniform K=96 with exact integer/near-integer splits.
                k_in = 96
                p = np.full(k_in, 1.0 / k_in, dtype=np.float64)
                phi = rng.standard_normal((k_in, d_nom)) if d_nom > 0 else np.empty((k_in, 0))
                r_expected = r_nom

            idx, w = randomized_moment_compress_1d(p, phi, k_tgt, rng, rank_cap_mode=True)
            k0_exp = k_tgt - r_expected + 1
            cap_exp = 1.0 / float(k0_exp)

            _assert_compression_invariants(p, phi, idx, w, k_tgt, tol_moment=1.0e-11)
            assert int(np.sum(w > 0.0)) <= k_tgt
            assert float(np.max(w)) <= cap_exp + 1.0e-12, (
                f"r={r_expected} mode={mode}: max(w)={float(np.max(w)):.6f} > 1/{k0_exp}={cap_exp:.6f}"
            )
            ess_slot, ess_hid = compute_compression_ess_stats(idx, w)
            assert float(ess_slot) >= float(k0_exp) - 1.0e-9, (
                f"r={r_expected} mode={mode}: ESS_slot={float(ess_slot):.4f} < {k0_exp}"
            )
            assert float(ess_slot) >= float(ess_hid) - 1.0e-12
            if mode == 1 and float(p[0]) == 0.91 and r_expected < k_tgt:
                # Heavy world p_0 = 0.91 MUST be split into >= floor(K_0 * 0.91) replica slots!
                assert int(np.sum((idx == 0) & (w > 0.0))) >= math.floor(k0_exp * 0.91)
                assert float(ess_slot) > 5.0 * float(ess_hid)
            if mode == 3 and d_nom > 0:
                assert abs(float(np.sum(w[idx == 0])) - 0.001) < 1.0e-12

    # Batched verification: d_eff <= 6 per-root QR tightening + heavy-world bypass + hetero band.
    g_b, k_b = 20, 192
    p_b = np.empty((g_b, k_b), dtype=np.float64)
    phi_b = np.zeros((g_b, k_b, 3), dtype=np.float64)
    r_exp_b = np.empty(g_b, dtype=np.intp)
    for g in range(g_b):
        if g < 4:
            # Quiet r_true = 1 (all constant) with heavy world.
            p_b[g] = _skewed_infonce_p_with_heavy_world(rng, k_in=k_b, p0=0.40, target_ess=5.0)
            phi_b[g] = 1.0
            r_exp_b[g] = 1
        elif g < 10:
            # Rank-deficient d_eff = 3 <= 6: col 1 == col 2 -> r_true = 3 -> tighter K_0 = 30!
            p_b[g] = _skewed_infonce_p_with_heavy_world(rng, k_in=k_b, p0=0.35, target_ess=6.0)
            c0 = rng.standard_normal(k_b)
            c1 = rng.standard_normal(k_b)
            phi_b[g, :, 0] = c0
            phi_b[g, :, 1] = c1
            phi_b[g, :, 2] = 2.0 * c1 - 0.5 * c0 + 3.0
            r_exp_b[g] = 3
        elif g < 16:
            # Full-rank r_true = 4 -> K_0 = 29.
            p_b[g] = _sharp_weights(rng, k_b, scale=2.0)
            phi_b[g] = rng.standard_normal((k_b, 3))
            r_exp_b[g] = 4
        else:
            # Sparse heavy-world n_act = 8 <= k_tgt with p_0 = 0.91 -> bypass fix active!
            p_b[g] = 0.0
            p_b[g, 0] = 0.91
            p_b[g, 1:8] = 0.09 / 7.0
            phi_b[g, :8, :] = rng.standard_normal((8, 3))
            r_exp_b[g] = 4

    idx_b, w_b = randomized_moment_compress_batch(p_b, phi_b, k_tgt, seed=6002, rank_cap_mode=True)
    es_b, eh_b = compute_compression_ess_stats(idx_b, w_b)
    for g in range(g_b):
        k0_g = k_tgt - int(r_exp_b[g]) + 1
        _assert_compression_invariants(
            p_b[g], phi_b[g], idx_b[g], w_b[g], k_tgt, tol_moment=1.0e-11
        )
        assert float(np.max(w_b[g])) <= 1.0 / float(k0_g) + 1.0e-12
        assert float(es_b[g]) >= float(k0_g) - 1.0e-9
        assert float(es_b[g]) >= float(eh_b[g]) - 1.0e-12
        if g >= 16:
            assert int(np.sum((idx_b[g] == 0) & (w_b[g] > 0.0))) >= math.floor(k0_g * 0.91)

    # Also verify hetero band with d_eff = 9 > 6 (`r in {2, 4, 6, 10}`) in batch rank_cap_mode.
    r_het = (2, 4, 6, 10)
    g_h = 16
    p_h = np.stack([_sharp_weights(rng, k_b, scale=2.1) for _ in range(g_h)], axis=0)
    phi_h = np.zeros((g_h, k_b, 9), dtype=np.float64)
    for g in range(g_h):
        rg = r_het[g % len(r_het)]
        phi_h[g, :, : rg - 1] = rng.standard_normal((k_b, rg - 1))
    idx_h, w_h = randomized_moment_compress_batch(p_h, phi_h, k_tgt, seed=6003, rank_cap_mode=True)
    es_h, _ = compute_compression_ess_stats(idx_h, w_h)
    for g in range(g_h):
        rg = r_het[g % len(r_het)]
        k0_g = k_tgt - rg + 1
        _assert_compression_invariants(
            p_h[g], phi_h[g], idx_h[g], w_h[g], k_tgt, tol_moment=1.0e-11
        )
        assert float(np.max(w_h[g])) <= 1.0 / float(k0_g) + 1.0e-12
        assert float(es_h[g]) >= float(k0_g) - 1.0e-9

    # Monte Carlo martingale unbiasedness `|E[w] - p| <= 3.5 SE` across 4,000 draws (`k=32, r=4`).
    k_mc, d_mc, n_mc = 64, 3, 4000
    phi_mc = rng.standard_normal((k_mc, d_mc))
    p_mc = np.empty(k_mc, dtype=np.float64)
    p_mc[0] = 0.35
    p_mc[1] = 0.001
    p_mc[2:] = (1.0 - 0.351) / float(k_mc - 2)

    m_mc = np.column_stack([np.ones(k_mc, dtype=np.float64), phi_mc])
    q_mc, _ = np.linalg.qr(m_mc, mode="reduced")
    u_raw = np.sin(2.0 * phi_mc[:, 0]) + 0.5 * (phi_mc[:, 1] ** 2) - np.cos(1.7 * phi_mc[:, 2])
    u_orth = u_raw - q_mc @ (q_mc.T @ u_raw)
    u_orth /= float(np.linalg.norm(u_orth))
    exact_u = float(p_mc @ u_orth)
    exact_mom = p_mc @ phi_mc

    p_b_mc = np.broadcast_to(p_mc, (n_mc, k_mc)).copy()
    phi_b_mc = np.broadcast_to(phi_mc, (n_mc, k_mc, d_mc)).copy()
    idx_mc, w_mc = randomized_moment_compress_batch(
        p_b_mc, phi_b_mc, k_tgt, seed=6004, rank_cap_mode=True
    )
    es_mc, _ = compute_compression_ess_stats(idx_mc, w_mc)
    assert float(np.min(es_mc)) >= 29.0 - 1.0e-9
    assert float(np.max(w_mc)) <= 1.0 / 29.0 + 1.0e-12
    mom_mc = np.einsum("gk,gkd->gd", w_mc, phi_mc[idx_mc])
    assert float(np.max(np.abs(mom_mc - exact_mom[None, :]))) < 1.0e-11

    u_draws = np.sum(w_mc * u_orth[idx_mc], axis=1)
    u_se = float(np.std(u_draws, ddof=1)) / math.sqrt(n_mc)
    assert abs(float(np.mean(u_draws)) - exact_u) < 3.5 * u_se

    p_acc = np.zeros(k_mc, dtype=np.float64)
    p_sq = np.zeros(k_mc, dtype=np.float64)
    for t in range(n_mc):
        p_t = np.bincount(idx_mc[t], weights=w_mc[t], minlength=k_mc)
        p_acc += p_t
        p_sq += p_t * p_t
    p_mean = p_acc / n_mc
    p_se = np.sqrt(np.maximum(p_sq / n_mc - p_mean * p_mean, 0.0) / n_mc)
    assert bool(np.all(np.abs(p_mean - p_mc) < 3.5 * p_se + 1.0e-13)), (
        f"Max z-score {float(np.max(np.abs(p_mean - p_mc) / np.maximum(p_se, 1e-13))):.2f} >= 3.5"
    )

    # Also check sparse heavy-world (n_act=10 <= 32, p_0=0.91) 1D unbiasedness over 4,000 draws.
    rng_sp = np.random.default_rng(6009)
    n_sp = 4000
    p_sp = np.zeros(10, dtype=np.float64)
    p_sp[0] = 0.91
    p_sp[1:] = 0.01
    phi_sp = rng_sp.standard_normal((10, 3))
    acc_sp = np.zeros(10, dtype=np.float64)
    sq_sp = np.zeros(10, dtype=np.float64)
    for _ in range(n_sp):
        i_s, w_s = randomized_moment_compress_1d(p_sp, phi_sp, k_tgt, rng_sp, rank_cap_mode=True)
        assert float(np.max(w_s)) <= 1.0 / 29.0 + 1.0e-12
        p_t = np.bincount(i_s, weights=w_s, minlength=10)
        acc_sp += p_t
        sq_sp += p_t * p_t
    pm_sp = acc_sp / n_sp
    pse_sp = np.sqrt(np.maximum(sq_sp / n_sp - pm_sp * pm_sp, 0.0) / n_sp)
    assert bool(np.all(np.abs(pm_sp - p_sp) < 3.5 * pse_sp + 1.0e-13))


def test_report6_compute_compression_ess_stats_and_two_stage_phi_stage1() -> None:
    """Breakthrough #7 (§14.6): ess_slot vs ess_hidden telemetry + distinct phi_stage1 two-stage."""
    # 1. Unique indices: ess_slot == ess_hidden identically (1D and 2D).
    idx_u = np.arange(32, dtype=np.int32)
    w_u = np.full(32, 1.0 / 32.0, dtype=np.float64)
    es_u, eh_u = compute_compression_ess_stats(idx_u, w_u)
    assert es_u.shape == () and eh_u.shape == ()
    assert math.isclose(float(es_u), 32.0, rel_tol=0.0, abs_tol=1.0e-12)
    assert math.isclose(float(eh_u), 32.0, rel_tol=0.0, abs_tol=1.0e-12)

    w_skew_u = np.array([0.5, 0.25, 0.15, 0.10, 0.0, 0.0], dtype=np.float64)
    idx_skew_u = np.array([10, 20, 30, 40, 10, 50], dtype=np.int32)
    es_su, eh_su = compute_compression_ess_stats(idx_skew_u, w_skew_u)
    exp_su = 1.0 / float(np.sum(w_skew_u * w_skew_u))
    assert math.isclose(float(es_su), exp_su, abs_tol=1.0e-12)
    assert math.isclose(float(eh_su), exp_su, abs_tol=1.0e-12)

    # 2. Replicated heavy world: 26 slots of world 7 + 3 slots of worlds {8,9,10} at 1/29 + 3 zero pads.
    idx_rep = np.array([7] * 26 + [8, 9, 10, 11, 12, 13], dtype=np.int32)
    w_rep = np.array([1.0 / 29.0] * 29 + [0.0, 0.0, 0.0], dtype=np.float64)
    es_r, eh_r = compute_compression_ess_stats(idx_rep, w_rep)
    exp_eh = 1.0 / ((26.0 / 29.0) ** 2 + 3.0 * (1.0 / 29.0) ** 2)
    assert math.isclose(float(es_r), 29.0, abs_tol=1.0e-12)
    assert math.isclose(float(eh_r), exp_eh, abs_tol=1.0e-12)
    assert float(es_r) > float(eh_r)

    # 3. Batched 2D including an all-zero invalid row.
    idx_2d = np.stack([idx_u, idx_rep, np.zeros(32, dtype=np.int32)], axis=0)
    w_2d = np.stack([w_u, w_rep, np.zeros(32, dtype=np.float64)], axis=0)
    es_2d, eh_2d = compute_compression_ess_stats(idx_2d, w_2d)
    assert es_2d.shape == (3,) and eh_2d.shape == (3,)
    assert math.isclose(float(es_2d[0]), 32.0, abs_tol=1.0e-12)
    assert math.isclose(float(eh_2d[0]), 32.0, abs_tol=1.0e-12)
    assert math.isclose(float(es_2d[1]), 29.0, abs_tol=1.0e-12)
    assert math.isclose(float(eh_2d[1]), exp_eh, abs_tol=1.0e-12)
    assert float(es_2d[2]) == 0.0 and float(eh_2d[2]) == 0.0

    # 4. Two-stage compression with distinct phi_stage0 (rank<=4) and phi_stage1 (rank<=2).
    rng = np.random.default_rng(6005)
    g_sz, k_prop = 12, 192
    worlds = rng.integers(0, 4, size=(g_sz, k_prop, 4, 37), dtype=np.uint8)
    wv = np.ones((g_sz, k_prop), dtype=np.uint8)
    wv[0, :] = 0  # invalid root
    log_w = rng.standard_normal((g_sz, k_prop)) * 2.3
    log_w[1, 0] = 6.0  # heavy world root
    phi0 = rng.standard_normal((g_sz, k_prop, 3))  # Stage 0: 4 actions -> 3 diffs (r <= 4)
    phi1 = rng.standard_normal((g_sz, k_prop, 1))  # Stage 1: 2 survivors -> 1 diff (r <= 2)

    res = compress_worlds_two_stage_np(
        worlds,
        wv,
        log_w,
        phi0,
        k_stage0=32,
        k_stage1=32,
        seed=6006,
        rank_cap_mode=True,
        phi_stage1=phi1,
    )
    # NamedTuple arity backward-compatible (11 fields), telemetry exposed via properties.
    assert len(res) == 11
    assert res.ess_slot_stage0[0] == 0.0 and res.ess_hidden_stage0[0] == 0.0
    assert res.ess_slot_stage1[0] == 0.0 and res.ess_hidden_stage1[0] == 0.0

    for g in range(1, g_sz):
        lw = log_w[g] - float(np.max(log_w[g]))
        p_g = np.exp(np.maximum(lw, -700.0))
        p_g /= float(np.sum(p_g))
        _assert_compression_invariants(p_g, phi0[g], res.idx_stage0[g], res.w_stage0[g], 32)
        _assert_compression_invariants(p_g, phi1[g], res.idx_stage1[g], res.w_stage1[g], 32)
        assert float(np.max(res.w_stage0[g])) <= 1.0 / 29.0 + 1.0e-12
        assert float(np.max(res.w_stage1[g])) <= 1.0 / 31.0 + 1.0e-12
        assert float(res.ess_slot_stage0[g]) >= 29.0 - 1.0e-9
        assert float(res.ess_slot_stage1[g]) >= 31.0 - 1.0e-9
        assert float(res.ess_slot_stage0[g]) >= float(res.ess_hidden_stage0[g]) - 1.0e-12
        assert float(res.ess_slot_stage1[g]) >= float(res.ess_hidden_stage1[g]) - 1.0e-12
    # Heavy world root 1 strictly separates slot ESS from hidden-world ESS.
    assert float(res.ess_slot_stage0[1]) > 2.0 * float(res.ess_hidden_stage0[1])
    assert float(res.ess_slot_stage1[1]) > 2.0 * float(res.ess_hidden_stage1[1])


def test_report6_action_diff_features_scoring_avoid4_and_rank_cap_e2e() -> None:
    """Breakthrough #6 + #7: dealer 6x vs 4x, multi-ron, Avoid4 cliff, and rank-cap exact preservation."""
    # Part 1: Exact dealer 6x vs non-dealer 4x, honba/kyotaku, multi-ron, high-bit face 33.
    g_sz, k_sz = 2, 4
    phys = np.zeros((g_sz, k_sz, 3, 4), dtype=np.uint32)
    tok = np.zeros((g_sz, 39, 128), dtype=np.uint16)

    for g in range(g_sz):
        for s in range(4):
            tok[g, 34 + s, 12] = _f32_to_bf16_u16(0.25)  # all 25,000 pts
        tok[g, 38, 7] = _f32_to_bf16_u16(0.5)  # South 1
    # Root 0: opp 0 is dealer, honba=2 (+600), kyotaku=1 (+1000).
    tok[0, 35, 4] = _f32_to_bf16_u16(1.0)
    tok[0, 38, 12] = _f32_to_bf16_u16(2.0 / 8.0)
    tok[0, 38, 13] = _f32_to_bf16_u16(1.0 / 4.0)
    # Root 1: no opp is dealer (Hero is dealer), honba=0, kyotaku=0.

    shortlist = np.array([[4, 10, 33, -1], [4, 10, 33, 20]], dtype=np.int32)

    # World k=0: opp 0 has legal Ron on face 4 with mean_bp=2000 (dealer 12k vs non-dealer 8k).
    phys[:, 0, 0, 1] = np.uint32(1 << 4)
    phys[:, 0, 0, 3] = _pack_w3_mean_bp(2000)

    # World k=1: opp 1 (non-dealer on both roots) has legal Ron on face 10 with mean_bp=240 (1000 pts).
    phys[:, 1, 1, 1] = np.uint32(1 << 10)
    phys[:, 1, 1, 3] = _pack_w3_mean_bp(240)

    # World k=2: multi-ron on face 33 (bit 3 in w2!) by opp 0 (bp=2000) AND opp 2 (bp=1000).
    phys[:, 2, 0, 2] = np.uint32(1 << 3)
    phys[:, 2, 0, 3] = _pack_w3_mean_bp(2000)
    phys[:, 2, 2, 2] = np.uint32(1 << 3)
    phys[:, 2, 2, 3] = _pack_w3_mean_bp(1000)

    # World k=3: single Ron on face 33 by opp 0 alone (bp=2000) for multi-ron dominance check.
    phys[:, 3, 0, 2] = np.uint32(1 << 3)
    phys[:, 3, 0, 3] = _pack_w3_mean_bp(2000)

    payoff = (90.0, 45.0, 0.0, -135.0)
    pay_arr = np.asarray(payoff, dtype=np.float64)
    phi_diff, ctrl_all = build_action_diff_compression_features_np(
        phys, tok, shortlist, payoff=payoff, incumbent_col=0
    )
    assert phi_diff.shape == (g_sz, k_sz, 3) and phi_diff.dtype == np.float64
    assert ctrl_all.shape == (g_sz, k_sz, 4) and ctrl_all.dtype == np.float64

    # Non-Ron worlds & padded slot -1 have exact 0.0 control value.
    assert ctrl_all[0, 0, 3] == 0.0
    assert ctrl_all[0, 1, 0] == 0.0
    assert ctrl_all[1, 0, 1] == 0.0

    # Exact score-transfer verification on root 0 k=0 (dealer 6x: 12000 + 600 honba, +1000 kyotaku).
    u_r0 = float(_soft_placement_utility_np(np.array([25000.0] * 4), np.array(0.5), pay_arr))
    sc_r0_k0 = np.array([25000.0 - 12600.0, 25000.0 + 13600.0, 25000.0, 25000.0])
    exp_r0_k0 = float(_soft_placement_utility_np(sc_r0_k0, np.array(0.5), pay_arr)) - u_r0
    assert math.isclose(float(ctrl_all[0, 0, 0]), exp_r0_k0, abs_tol=1.0e-12)

    # Exact score-transfer verification on root 1 k=0 (non-dealer 4x: 8000, 0 honba/kyotaku).
    sc_r1_k0 = np.array([25000.0 - 8000.0, 25000.0 + 8000.0, 25000.0, 25000.0])
    exp_r1_k0 = float(_soft_placement_utility_np(sc_r1_k0, np.array(0.5), pay_arr)) - u_r0
    assert math.isclose(float(ctrl_all[1, 0, 0]), exp_r1_k0, abs_tol=1.0e-12)
    assert ctrl_all[0, 0, 0] < ctrl_all[1, 0, 0] < 0.0  # dealer 6x + bonus strictly worse than 4x

    # Exact ceil-100 non-dealer 240bp -> 1000 pts on root 1 k=1.
    sc_r1_k1 = np.array([25000.0 - 1000.0, 25000.0, 25000.0 + 1000.0, 25000.0])
    exp_r1_k1 = float(_soft_placement_utility_np(sc_r1_k1, np.array(0.5), pay_arr)) - u_r0
    assert math.isclose(float(ctrl_all[1, 1, 1]), exp_r1_k1, abs_tol=1.0e-12)

    # Exact multi-ron on root 0 k=2: opp 0 (dealer, first winner) gets 12000+600+1000=13600,
    # opp 2 (non-dealer) gets 4000, Hero pays 12000+4000+600=16600.
    sc_r0_k2 = np.array([25000.0 - 16600.0, 25000.0 + 13600.0, 25000.0, 25000.0 + 4000.0])
    exp_r0_k2 = float(_soft_placement_utility_np(sc_r0_k2, np.array(0.5), pay_arr)) - u_r0
    assert math.isclose(float(ctrl_all[0, 2, 2]), exp_r0_k2, abs_tol=1.0e-12)
    assert ctrl_all[0, 2, 2] < ctrl_all[0, 3, 2] < 0.0  # double ron strictly worse than single ron

    # Paired differences check (`incumbent_col=0` and `incumbent_col=2`).
    for j, c in enumerate((1, 2, 3)):
        assert np.allclose(phi_diff[:, :, j], ctrl_all[:, :, c] - ctrl_all[:, :, 0], atol=1.0e-12)
    phi_inc2, _ = build_action_diff_compression_features_np(
        phys, tok, shortlist, payoff=payoff, incumbent_col=2
    )
    for j, c in enumerate((0, 1, 3)):
        assert np.allclose(phi_inc2[:, :, j], ctrl_all[:, :, c] - ctrl_all[:, :, 2], atol=1.0e-12)

    # Part 2: Avoid4 placement cliff sensitivity (Report #6 §13.3):
    # Losing 2,000 pts near 4th has strictly larger |C_m| than losing 8,000 pts safely in 2nd!
    tok_cliff = np.zeros((2, 39, 128), dtype=np.float32)
    # Root 0: Hero=14,500 (3rd, +1,000 above 4th), opps=[40,000, 32,000, 13,500], South 3 (0.75).
    tok_cliff[0, 34:38, 12] = np.array([14500.0, 40000.0, 32000.0, 13500.0]) / 100000.0
    tok_cliff[0, 38, 7] = 0.75
    # Root 1: Hero=33,000 (safely 2nd), opps=[45,000, 12,000, 10,000], South 3 (0.75).
    tok_cliff[1, 34:38, 12] = np.array([33000.0, 45000.0, 12000.0, 10000.0]) / 100000.0
    tok_cliff[1, 38, 7] = 0.75

    phys_cliff = np.zeros((2, 2, 3, 4), dtype=np.uint32)
    # Root 0 k=0: lose 2,000 pts (bp=500, non-dealer) to 4th place (opp 2).
    phys_cliff[0, 0, 2, 1] = np.uint32(1 << 5)
    phys_cliff[0, 0, 2, 3] = _pack_w3_mean_bp(500)
    # Root 1 k=0: lose 8,000 pts (bp=2000, non-dealer) to 1st place (opp 0).
    phys_cliff[1, 0, 0, 1] = np.uint32(1 << 5)
    phys_cliff[1, 0, 0, 3] = _pack_w3_mean_bp(2000)

    sl_cliff = np.array([[5, 6], [5, 6]], dtype=np.int32)
    _, ctrl_cliff = build_action_diff_compression_features_np(
        phys_cliff, tok_cliff, sl_cliff, payoff=payoff
    )
    loss_2k_near_4th = abs(float(ctrl_cliff[0, 0, 0]))
    loss_8k_safe_2nd = abs(float(ctrl_cliff[1, 0, 0]))
    assert loss_2k_near_4th > 10.0 * loss_8k_safe_2nd, (
        f"Expected Avoid4 cliff |C(-2k near 4th)|={loss_2k_near_4th:.2f} >> "
        f"|C(-8k safe 2nd)|={loss_8k_safe_2nd:.2f}"
    )

    # Part 3: per_world_ron_du direct override + M=2 / M=1 / M=0 shapes.
    rng = np.random.default_rng(6007)
    du_ov = rng.standard_normal((2, 4, 2))
    phi_ov, ctrl_ov = build_action_diff_compression_features_np(
        phys, tok, np.array([[4, 10], [4, 10]], dtype=np.int32), per_world_ron_du=du_ov
    )
    assert np.array_equal(ctrl_ov, du_ov)
    assert phi_ov.shape == (2, 4, 1)
    assert np.allclose(phi_ov[:, :, 0], du_ov[:, :, 1] - du_ov[:, :, 0], atol=1.0e-12)

    phi_m1, ctrl_m1 = build_action_diff_compression_features_np(
        phys, tok, np.array([[4], [10]], dtype=np.int32)
    )
    assert phi_m1.shape == (2, 4, 0) and ctrl_m1.shape == (2, 4, 1)

    # Part 4: End-to-end exact pathwise preservation of all 3 paired action differences
    # C_{1b}, C_{2b}, C_{3b} under rank_cap_mode=True with ESS_slot >= 29.0 (and >= 31.0 for M=2).
    g_e2e, k_e2e = 24, 192
    phys_e2e = np.zeros((g_e2e, k_e2e, 3, 4), dtype=np.uint32)
    tok_e2e = np.zeros((g_e2e, 39, 128), dtype=np.float32)
    sl_e2e = rng.integers(0, 34, size=(g_e2e, 4), dtype=np.int32)
    for g in range(g_e2e):
        # Ensure 4 distinct shortlist faces per root so all 3 action differences are active.
        sl_e2e[g] = rng.choice(34, size=4, replace=False).astype(np.int32)
        sc = rng.uniform(12000.0, 38000.0, size=4)
        tok_e2e[g, 34:38, 12] = (sc / 100000.0).astype(np.float32)
        tok_e2e[g, 35 + (g % 3), 4] = 1.0
        tok_e2e[g, 38, 7] = float(rng.uniform(0.1, 1.0))
        tok_e2e[g, 38, 12] = float(rng.integers(0, 4)) / 8.0
        tok_e2e[g, 38, 13] = float(rng.integers(0, 3)) / 4.0
        for o in range(3):
            # Populate realistic Ron events across the 4 shortlist tiles with varying bp.
            hit_worlds = rng.random(k_e2e) < 0.18
            for k in np.flatnonzero(hit_worlds).tolist():
                f_pick = int(sl_e2e[g, int(rng.integers(0, 4))])
                if f_pick < 32:
                    phys_e2e[g, k, o, 1] |= np.uint32(1 << f_pick)
                else:
                    phys_e2e[g, k, o, 2] |= np.uint32(1 << (2 + (f_pick - 32)))
                bp_pick = int(rng.choice([240, 480, 960, 2000, 3000]))
                phys_e2e[g, k, o, 3] = _pack_w3_mean_bp(bp_pick)

    phi4, ctrl4 = build_action_diff_compression_features_np(
        phys_e2e, tok_e2e, sl_e2e, payoff=payoff
    )
    phi2, _ = build_action_diff_compression_features_np(
        phys_e2e, tok_e2e, sl_e2e[:, :2], payoff=payoff
    )
    assert phi4.shape == (g_e2e, k_e2e, 3)
    assert phi2.shape == (g_e2e, k_e2e, 1)

    worlds_e2e = rng.integers(0, 4, size=(g_e2e, k_e2e, 4, 37), dtype=np.uint8)
    wv_e2e = np.ones((g_e2e, k_e2e), dtype=np.uint8)
    log_w_e2e = rng.standard_normal((g_e2e, k_e2e)) * 2.1
    log_w_e2e[0, 0] = 6.5  # strong heavy-world peak

    res_e2e = compress_worlds_two_stage_np(
        worlds_e2e,
        wv_e2e,
        log_w_e2e,
        phi4,
        k_stage0=32,
        k_stage1=32,
        seed=6008,
        rank_cap_mode=True,
        phi_stage1=phi2,
    )
    for g in range(g_e2e):
        lw = log_w_e2e[g] - float(np.max(log_w_e2e[g]))
        p_g = np.exp(np.maximum(lw, -700.0))
        p_g /= float(np.sum(p_g))

        # Exact pathwise preservation of all 3 paired action differences C_{1b}, C_{2b}, C_{3b}!
        for c in (1, 2, 3):
            diff_exact = float(p_g @ (ctrl4[g, :, c] - ctrl4[g, :, 0]))
            diff_comp = float(
                res_e2e.w_stage0[g]
                @ (ctrl4[g, res_e2e.idx_stage0[g], c] - ctrl4[g, res_e2e.idx_stage0[g], 0])
            )
            assert abs(diff_comp - diff_exact) < 1.0e-11
        assert float(np.max(res_e2e.w_stage0[g])) <= 1.0 / 29.0 + 1.0e-12
        assert float(res_e2e.ess_slot_stage0[g]) >= 29.0 - 1.0e-9

        # Stage 1 (2 survivors -> 1 paired difference): ESS_slot >= 31.0, max_w <= 1/31!
        diff1_exact = float(p_g @ (ctrl4[g, :, 1] - ctrl4[g, :, 0]))
        diff1_comp = float(
            res_e2e.w_stage1[g]
            @ (ctrl4[g, res_e2e.idx_stage1[g], 1] - ctrl4[g, res_e2e.idx_stage1[g], 0])
        )
        assert abs(diff1_comp - diff1_exact) < 1.0e-11
        assert float(np.max(res_e2e.w_stage1[g])) <= 1.0 / 31.0 + 1.0e-12
        assert float(res_e2e.ess_slot_stage1[g]) >= 31.0 - 1.0e-9


def test_wave74c_theorem115_arena_payoff_default_and_threading() -> None:
    """Lean Theorem #115: Arena (1.0, 0.6, 0.0, -1.2) default & explicit payoff=u4 threading."""
    import inspect
    from types import SimpleNamespace

    from hydra3_v8 import _runtime as rt
    from hydra3_v8 import blind_fork_eval as bfe
    from hydra3_v8 import search_v8_tpu as sv8

    sig = inspect.signature(build_action_diff_compression_features_np)
    assert sig.parameters["payoff"].default == (1.0, 0.6, 0.0, -1.2)

    rng = np.random.default_rng(7401)
    g_sz, k_prop = 3, 192
    phys = np.zeros((g_sz, k_prop, 3, 4), dtype=np.uint32)
    tok = np.zeros((g_sz, 39, 128), dtype=np.float32)
    sl = np.array([[4, 10, 22, 33], [1, 7, 15, 29], [2, 8, 19, 31]], dtype=np.int32)
    for g in range(g_sz):
        # Asymmetric scores so Arena (40:60:120) vs Tenhou (45:45:135) produce distinct ratios.
        tok[g, 34:38, 12] = np.array([29500.0, 32000.0, 22500.0, 16000.0], dtype=np.float32) / 1e5
        tok[g, 35 + (g % 3), 4] = 1.0
        tok[g, 38, 7] = 0.65
        for o in range(3):
            for k in np.flatnonzero(rng.random(k_prop) < 0.22).tolist():
                f_pick = int(sl[g, int(rng.integers(0, 4))])
                if f_pick < 32:
                    phys[g, k, o, 1] |= np.uint32(1 << f_pick)
                else:
                    phys[g, k, o, 2] |= np.uint32(1 << (2 + (f_pick - 32)))
                phys[g, k, o, 3] = _pack_w3_mean_bp(int(rng.choice([240, 480, 960, 2000])))

    phi_def, ctrl_def = build_action_diff_compression_features_np(phys, tok, sl)
    phi_arena, ctrl_arena = build_action_diff_compression_features_np(
        phys, tok, sl, payoff=(1.0, 0.6, 0.0, -1.2)
    )
    phi_pl120, ctrl_pl120 = build_action_diff_compression_features_np(
        phys, tok, sl, payoff=(90.0, 50.0, -10.0, -130.0)
    )
    _, ctrl_tenhou = build_action_diff_compression_features_np(
        phys, tok, sl, payoff=(90.0, 45.0, 0.0, -135.0)
    )
    assert np.array_equal(phi_def, phi_arena)
    assert np.array_equal(ctrl_def, ctrl_arena)
    # PL120 = 100 * Arena - 10 => exact affine scaling factor 100.0 on settlement deltas.
    assert np.allclose(ctrl_pl120, 100.0 * ctrl_def, rtol=1.0e-12, atol=1.0e-12)
    assert np.allclose(phi_pl120, 100.0 * phi_def, rtol=1.0e-12, atol=1.0e-12)
    # Tenhou has 1:1:3 spacing vs Arena 2:3:6 spacing, so not collinear even up to scalar rescaling.
    nz_t = np.abs(ctrl_def) > 1.0e-4
    ratios = ctrl_tenhou[nz_t] / ctrl_def[nz_t]
    assert float(np.ptp(ratios)) > 1.0

    # Custom payoff propagation through cube_compress_two_stage_packed_np & V8SearchEngine.
    custom_u4 = np.array([1.35, 0.35, -0.35, -1.35], dtype=np.float32)
    _, ctrl_custom = build_action_diff_compression_features_np(phys, tok, sl, payoff=custom_u4)
    assert not np.allclose(ctrl_custom, ctrl_def)

    worlds = np.zeros((g_sz, k_prop, 4, 37), dtype=np.uint8)
    for k in range(k_prop):
        worlds[:, k, 0, 0] = k
    wv = np.ones((g_sz, k_prop), dtype=np.uint8)
    lw = rng.standard_normal((g_sz, k_prop)) * 1.8

    s2_ctx: dict[str, object] = {}
    w_o, _, wt_o, _ = rt.cube_compress_two_stage_packed_np(
        worlds,
        wv,
        lw,
        phys,
        tok,
        64,
        7402,
        shortlist_tile_faces=sl,
        rank_cap_mode=True,
        use_action_diff_features=True,
        payoff=custom_u4,
        stage2_ctx_out=s2_ctx,
    )
    assert np.allclose(np.asarray(s2_ctx["ctrl_all"]), ctrl_custom, atol=1.0e-12)
    for g in range(g_sz):
        lw_g = lw[g] - float(np.max(lw[g]))
        p_g = np.exp(np.maximum(lw_g, -700.0))
        p_g /= float(np.sum(p_g))
        idx_s0 = w_o[g, :32, 0, 0].astype(np.intp)
        w_s0 = 2.0 * wt_o[g, :32]
        for c in (1, 2, 3):
            ex_d = float(p_g @ (ctrl_custom[g, :, c] - ctrl_custom[g, :, 0]))
            cp_d = float(w_s0 @ (ctrl_custom[g, idx_s0, c] - ctrl_custom[g, idx_s0, 0]))
            assert abs(cp_d - ex_d) < 1.0e-11

    class _MockMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: object, sb_list: list[bytes], *_a: object, **kw: object
        ) -> dict[str, object]:
            gn = len(sb_list)
            kk = int(kw["K"])  # type: ignore[arg-type]
            return {
                "worlds_4x37": worlds[:gn, :kk].copy(),
                "world_valid": wv[:gn, :kk].copy(),
                "log_lik_delta": lw[:gn, :kk].copy(),
            }

        def compute_world_physics_batch(
            self, _sp: object, sb_list: list[bytes], w_in: np.ndarray, *_a: object
        ) -> np.ndarray:
            return phys[: len(sb_list), : int(w_in.shape[1])].copy()

    cfg = sv8.V8SearchConfig(
        cand_ckpt="a.st", opp_ckpt="b.st", k_worlds=64, k_prop=k_prop, resampler="rank_cube"
    )
    eng = sv8.V8SearchEngine(
        cfg=cfg,
        mext=_MockMext(),
        eval_pool=None,
        sp=SimpleNamespace(num_slots=2),
        root_actor_fn=lambda *_a: {},
        portfolio_infer_params=(),
        portfolio_rollout_jits=(),
        pub_splits={},
        rollout_buckets=(),
        wave_cap=64,
        u4_payoff=custom_u4,
        sharding=None,
        b2_logit_bias=0.0,
    )
    s2_eng: dict[str, object] = {}
    eng._sample_hard_worlds(
        [f"R{i}".encode() for i in range(g_sz)],
        tok,
        None,
        None,
        None,
        7403,
        shortlist_tile_faces=sl,
        rank_cube_stage2_ctx=s2_eng,
    )
    assert np.allclose(np.asarray(s2_eng["ctrl_all"]), ctrl_custom, atol=1.0e-12)

    # Also verify blind_fork_eval._sample_worlds_semi_oracle_chunk threads payoff -> cube_compress.
    seen_payoffs: list[object] = []
    orig_cc = rt.cube_compress_two_stage_packed_np

    def _spy_cc(
        *args: object, **kwargs: object
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        seen_payoffs.append(kwargs.get("payoff"))
        return orig_cc(*args, **kwargs)  # type: ignore[arg-type]

    rt.cube_compress_two_stage_packed_np = _spy_cc  # type: ignore[assignment]
    try:
        bfe._sample_worlds_semi_oracle_chunk(
            cfg=cfg,
            mext=_MockMext(),
            sp=SimpleNamespace(num_slots=2),
            mod=SimpleNamespace(
                hero_meta={},
                infonce_meta=None,
                infonce_jit=None,
                infonce_params=None,
                infonce_use_physics=False,
                sharding=None,
            ),
            b2_bias=0.0,
            sb_c=[f"R{i}".encode() for i in range(g_sz)],
            tok_c=tok,
            b1_c=None,
            b2_c=None,
            enc_c=None,
            seed_c=7404,
            ctm=np.zeros((g_sz, 34), dtype=np.uint8),
            sl_mask=np.zeros((g_sz, 34), dtype=np.uint8),
            sb_sn=None,
            sb_mk=None,
            w_true_c=worlds[:, 0].copy(),
            phys_true_c=phys[:, 0].copy(),
            wtv_c=np.ones((g_sz,), dtype=np.uint8),
            mode="tenpai_non_rii",
            shortlist_tile_faces=sl,
            payoff=custom_u4,
        )
    finally:
        rt.cube_compress_two_stage_packed_np = orig_cc  # type: ignore[assignment]
    assert len(seen_payoffs) == 1
    assert np.allclose(np.asarray(seen_payoffs[0], dtype=np.float32), custom_u4)


def test_wave74c_theorem111_score_offset_mode_deployment_guard() -> None:
    """Lean Theorem #111: legacy `ratio_only` subtracts `log_w_base`; exact/default keeps full."""
    from types import SimpleNamespace

    from hydra3_v8 import _runtime as rt
    from hydra3_v8 import blind_fork_eval as bfe
    from hydra3_v8 import search_v8_tpu as sv8

    assert rt.resolve_infonce_score_offset_mode(None) == ""
    assert rt.resolve_infonce_score_offset_mode({}) == ""
    assert (
        rt.resolve_infonce_score_offset_mode({"score_offset_mode": "  RATIO_ONLY "}) == "ratio_only"
    )
    assert (
        rt.resolve_infonce_score_offset_mode({"score_offset_mode": "log_w_mis_exact"})
        == "log_w_mis_exact"
    )
    assert (
        rt.resolve_infonce_score_offset_mode({"score_offset_mode": "log_w_base_exact"})
        == "log_w_base_exact"
    )
    # DRIFT-W74-1: legacy pre-Wave-74 metadata (absent/empty `score_offset_mode`).
    assert rt.resolve_infonce_score_offset_mode({"proposal_mode": "defensive_mis"}) == "ratio_only"
    assert (
        rt.resolve_infonce_score_offset_mode(
            {"score_offset_mode": "  ", "proposal_mode": "DEFENSIVE_MIS"}
        )
        == "ratio_only"
    )
    assert (
        rt.resolve_infonce_score_offset_mode(
            {"proposal_mode": "joint_dfa_lpl", "joint_dfa_mode": "scarcity_seq"}
        )
        == "ratio_only"
    )
    assert (
        rt.resolve_infonce_score_offset_mode(
            {"proposal_mode": "joint_dfa_lpl", "joint_dfa_mode": "scarcity_imh"}
        )
        == ""
    )
    assert rt.resolve_infonce_score_offset_mode({"proposal_mode": "legacy"}) == ""
    assert rt.resolve_infonce_score_offset_mode({"proposal_mode": "constructive"}) == ""
    assert (
        rt.resolve_infonce_score_offset_mode(
            {"score_offset_mode": "log_w_mis_exact", "proposal_mode": "defensive_mis"}
        )
        == "log_w_mis_exact"
    )
    assert (
        rt.resolve_infonce_score_offset_mode(
            {
                "score_offset_mode": "log_w_base_exact",
                "proposal_mode": "joint_dfa_lpl",
                "joint_dfa_mode": "scarcity_seq",
            }
        )
        == "log_w_base_exact"
    )

    rng = np.random.default_rng(7411)
    g_sz, k_prop = 2, 192
    worlds = np.zeros((g_sz, k_prop, 4, 37), dtype=np.uint8)
    for k in range(k_prop):
        worlds[:, k, 0, 0] = k
    wv = np.ones((g_sz, k_prop), dtype=np.uint8)
    wv[0, -2:] = 0  # dead-end worlds to guard against (-inf) - (-inf) NaN
    lw_base = rng.standard_normal((g_sz, k_prop)) * 0.9
    lw_ratio = rng.standard_normal((g_sz, k_prop)) * 0.5
    lw_mis = lw_base + lw_ratio
    lw_base[0, -2:] = -np.inf
    lw_mis[0, -2:] = -np.inf
    ic_sc = rng.standard_normal((g_sz, k_prop)).astype(np.float32) * 0.7
    phys = np.zeros((g_sz, k_prop, 3, 4), dtype=np.uint32)
    tok = np.zeros((g_sz, 39, 128), dtype=np.float32)
    sl = np.array([[4, 10, 22, 33], [1, 7, 15, 29]], dtype=np.int32)
    b1 = np.full((g_sz, 4, 37), 0.25, dtype=np.float32)
    b2 = np.full((g_sz, 3, 34), 0.1, dtype=np.float32)
    sb_list = [b"M0", b"M1"]

    class _FakeMisSeqMext:
        def sample_defensive_mis_worlds_batch(
            self, _sp: object, sb_in: list[bytes], *_a: object, **kw: object
        ) -> dict[str, object]:
            gn = len(sb_in)
            kk = int(kw["k_ordinary"]) + int(kw["k_marked_ron"]) + int(kw["k_marked_hv"])  # type: ignore[arg-type]
            return {
                "worlds_4x37": worlds[:gn, :kk].copy(),
                "world_valid": wv[:gn, :kk].copy(),
                "log_w_mis_f64": lw_mis[:gn, :kk].copy(),
                "log_w_base_f64": lw_base[:gn, :kk].copy(),
                "branch_id_u8": np.zeros((gn, kk), dtype=np.uint8),
                "in_e_u8": np.zeros((gn, kk), dtype=np.uint8),
                "in_v_u8": np.zeros((gn, kk), dtype=np.uint8),
                "p_e_f64": np.full((gn,), 0.1, dtype=np.float64),
                "p_v_f64": np.full((gn,), 0.05, dtype=np.float64),
                "target_seat_i32": np.zeros((gn,), dtype=np.int32),
                "dead_end_count": 2,
                "fallback_count": 0,
                "raw_riichi_invalid": 0,
            }

        def sample_joint_dfa_worlds_batch(
            self, _sp: object, sb_in: list[bytes], *_a: object, **kw: object
        ) -> dict[str, object]:
            gn = len(sb_in)
            kk = int(kw["K"])  # type: ignore[arg-type]
            return {
                "worlds_4x37": worlds[:gn, :kk].copy(),
                "world_valid": wv[:gn, :kk].copy(),
                "log_weight_f64": lw_base[:gn, :kk].copy(),
                "accept_rate_f64": np.ones((gn,), dtype=np.float64),
                "fallback_count": 0,
                "active_modes_total": 0,
                "raw_riichi_invalid": 0,
            }

        def compute_world_physics_batch(
            self, _sp: object, sb_in: list[bytes], w_in: np.ndarray, *_a: object
        ) -> np.ndarray:
            return phys[: len(sb_in), : int(w_in.shape[1])].copy()

    def _ic_fn(_p: object, _e: object, w_pad: np.ndarray, *_r: object) -> np.ndarray:
        out = np.zeros((int(w_pad.shape[0]), k_prop), dtype=np.float32)
        out[:g_sz] = ic_sc
        return out

    temp = 1.25
    exp_full_mis = np.where(wv > 0, ic_sc.astype(np.float64) / temp + lw_mis, -np.inf)
    exp_ratio_only_mis = np.where(wv > 0, ic_sc.astype(np.float64) / temp + lw_ratio, -np.inf)
    exp_full_seq = np.where(wv > 0, ic_sc.astype(np.float64) / temp + lw_base, -np.inf)
    exp_ratio_only_seq = np.where(wv > 0, ic_sc.astype(np.float64) / temp, -np.inf)

    def _softmax_expected(lw_mat: np.ndarray) -> np.ndarray:
        p, _, _ = rt._softmax_valid_p_norm_np(wv, lw_mat, 1.0)
        return p

    # Capture exact lw_final via stage2_ctx_out["p_norm"] under rank_cube!
    for meta, exp_lw in (
        ({"score_offset_mode": "ratio_only"}, exp_ratio_only_mis),
        ({"proposal_mode": "defensive_mis"}, exp_ratio_only_mis),
        ({"score_offset_mode": "log_w_mis_exact"}, exp_full_mis),
        ({"score_offset_mode": "log_w_mis_exact", "proposal_mode": "defensive_mis"}, exp_full_mis),
        ({"proposal_mode": "legacy"}, exp_full_mis),
        ({}, exp_full_mis),
        (None, exp_full_mis),
    ):
        s2_c: dict[str, object] = {}
        cfg_mis = sv8.V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=64,
            k_prop=k_prop,
            infonce_ckpt="ic.st",
            infonce_temp=temp,
            proposal_mode="defensive_mis",
            resampler="rank_cube",
        )
        rt.sample_hard_worlds(
            cfg=cfg_mis,
            mext=_FakeMisSeqMext(),
            sp="SP",
            telemetry=sv8.V8SearchTelemetry(),
            b2_logit_bias=0.0,
            infonce_score_fn=_ic_fn,
            infonce_params="P",
            infonce_use_physics=False,
            sharding=None,
            sb_list=sb_list,
            tok_h=tok,
            b1_h=b1,
            b2_h=b2,
            enc_h=np.zeros((g_sz, 39, 8), dtype=np.float32),
            seed_u64=7412,
            shortlist_tile_faces=sl,
            rank_cube_stage2_ctx=s2_c,
            infonce_meta=meta,
        )
        p_got = np.asarray(s2_c["p_norm"], dtype=np.float64)
        assert bool(np.all(np.isfinite(p_got)))
        assert np.allclose(p_got, _softmax_expected(exp_lw), atol=1.0e-12)

    # use_ic=False ignores ratio_only and keeps full lw_mis!
    s2_noic: dict[str, object] = {}
    rt.sample_hard_worlds(
        cfg=sv8.V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=64,
            k_prop=k_prop,
            proposal_mode="defensive_mis",
            resampler="rank_cube",
        ),
        mext=_FakeMisSeqMext(),
        sp="SP",
        telemetry=sv8.V8SearchTelemetry(),
        b2_logit_bias=0.0,
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=sb_list,
        tok_h=tok,
        b1_h=b1,
        b2_h=b2,
        enc_h=None,
        seed_u64=7413,
        shortlist_tile_faces=sl,
        rank_cube_stage2_ctx=s2_noic,
        infonce_meta={"score_offset_mode": "ratio_only"},
    )
    assert np.allclose(
        np.asarray(s2_noic["p_norm"], dtype=np.float64),
        _softmax_expected(np.where(wv > 0, lw_mis, -np.inf)),
        atol=1.0e-12,
    )

    # scarcity_seq: log_w_base_exact & default keep log_weight_f64; ratio_only avoids double-count.
    for meta, exp_lw in (
        ({"score_offset_mode": "log_w_base_exact"}, exp_full_seq),
        (
            {
                "score_offset_mode": "log_w_base_exact",
                "proposal_mode": "joint_dfa_lpl",
                "joint_dfa_mode": "scarcity_seq",
            },
            exp_full_seq,
        ),
        (None, exp_full_seq),
        ({"score_offset_mode": "ratio_only"}, exp_ratio_only_seq),
        ({"proposal_mode": "joint_dfa_lpl", "joint_dfa_mode": "scarcity_seq"}, exp_ratio_only_seq),
    ):
        s2_sq: dict[str, object] = {}
        cfg_sq = sv8.V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=64,
            k_prop=k_prop,
            infonce_ckpt="ic.st",
            infonce_temp=temp,
            proposal_mode="joint_dfa_lpl",
            joint_dfa_mode="scarcity_seq",
            resampler="rank_cube",
        )
        rt.sample_hard_worlds(
            cfg=cfg_sq,
            mext=_FakeMisSeqMext(),
            sp="SP",
            telemetry=sv8.V8SearchTelemetry(),
            b2_logit_bias=0.0,
            infonce_score_fn=_ic_fn,
            infonce_params="P",
            infonce_use_physics=False,
            sharding=None,
            sb_list=sb_list,
            tok_h=tok,
            b1_h=b1,
            b2_h=b2,
            enc_h=np.zeros((g_sz, 39, 8), dtype=np.float32),
            seed_u64=7414,
            shortlist_tile_faces=sl,
            rank_cube_stage2_ctx=s2_sq,
            infonce_meta=meta,
        )
        assert np.allclose(
            np.asarray(s2_sq["p_norm"], dtype=np.float64), _softmax_expected(exp_lw), atol=1.0e-12
        )

    # blind_fork_eval._sample_worlds_semi_oracle_chunk matches the exact same ratio_only guard!
    seen_lw_bfe: list[np.ndarray] = []
    orig_cc = rt.cube_compress_two_stage_packed_np

    def _spy_cc_lw(
        w_r: np.ndarray, wv_r: np.ndarray, lw_f: np.ndarray, *a: object, **kw: object
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        seen_lw_bfe.append(np.asarray(lw_f, dtype=np.float64).copy())
        return orig_cc(w_r, wv_r, lw_f, *a, **kw)  # type: ignore[arg-type]

    rt.cube_compress_two_stage_packed_np = _spy_cc_lw  # type: ignore[assignment]
    try:
        for meta, exp_lw in (
            ({"score_offset_mode": "ratio_only"}, exp_ratio_only_mis),
            ({"proposal_mode": "defensive_mis"}, exp_ratio_only_mis),
            ({"score_offset_mode": "log_w_mis_exact"}, exp_full_mis),
        ):
            seen_lw_bfe.clear()
            bfe._sample_worlds_semi_oracle_chunk(
                cfg=sv8.V8SearchConfig(
                    cand_ckpt="a.st",
                    opp_ckpt="b.st",
                    k_worlds=64,
                    k_prop=k_prop,
                    infonce_ckpt="ic.st",
                    infonce_temp=temp,
                    proposal_mode="defensive_mis",
                    resampler="rank_cube",
                ),
                mext=_FakeMisSeqMext(),
                sp="SP",
                mod=SimpleNamespace(
                    hero_meta={},
                    infonce_meta=meta,
                    infonce_jit=_ic_fn,
                    infonce_params="P",
                    infonce_use_physics=False,
                    sharding=None,
                ),
                b2_bias=0.0,
                sb_c=sb_list,
                tok_c=tok,
                b1_c=b1,
                b2_c=b2,
                enc_c=np.zeros((g_sz, 39, 8), dtype=np.float32),
                seed_c=7415,
                ctm=np.zeros((g_sz, 34), dtype=np.uint8),
                sl_mask=np.zeros((g_sz, 34), dtype=np.uint8),
                sb_sn=None,
                sb_mk=None,
                w_true_c=worlds[:, 0].copy(),
                phys_true_c=phys[:, 0].copy(),
                wtv_c=np.ones((g_sz,), dtype=np.uint8),
                mode="tenpai_non_rii",
                shortlist_tile_faces=sl,
            )
            assert len(seen_lw_bfe) == 1
            assert np.allclose(
                _softmax_expected(seen_lw_bfe[0]), _softmax_expected(exp_lw), atol=1.0e-12
            )
    finally:
        rt.cube_compress_two_stage_packed_np = orig_cc  # type: ignore[assignment]


def test_wave74c_theorem113_rank_cap_retry_hardening_ill_conditioned() -> None:
    """Lean Theorem #113: rank_cap_mode retry preserves <= 1/(k-r+1) cap & exact unbiasedness."""
    import hydra3_v8.balanced_compress as bc

    rng = np.random.default_rng(7421)
    k_in, k_tgt = 192, 32

    # Part 1: Ill-conditioned & nearly-collinear moment banks across 1D, same-rank, & hetero batch.
    for eps_cond in (1.0e-5, 1.0e-7, 1.0e-9):
        base_col = rng.standard_normal(k_in)
        phi_ill = np.column_stack(
            [
                base_col,
                base_col + eps_cond * rng.standard_normal(k_in),
                0.5 * base_col - 0.3 * (base_col**2) + eps_cond * rng.standard_normal(k_in),
            ]
        )
        p_ill = _skewed_infonce_p_with_heavy_world(rng, k_in=k_in, p0=0.42, target_ess=7.0)
        idx_1d, w_1d = randomized_moment_compress_1d(p_ill, phi_ill, k_tgt, rng, rank_cap_mode=True)
        # Compute exact numerical rank matching the compressor's normalized row space.
        phi_n = bc._normalize_features_1d(phi_ill)
        M_chk = np.vstack([np.ones((1, k_in), dtype=np.float64), phi_n.T])
        r_true = int(bc._extract_independent_rows(M_chk, 1.0e-12).shape[0])
        k0_exp = k_tgt - r_true + 1
        _assert_compression_invariants(p_ill, phi_ill, idx_1d, w_1d, k_tgt, tol_moment=1.0e-10)
        assert float(np.max(w_1d)) <= 1.0 / float(k0_exp) + 1.0e-12
        es_1d, _ = compute_compression_ess_stats(idx_1d, w_1d)
        assert float(es_1d) >= float(k0_exp) - 1.0e-9

    # Batched ill-conditioned bank (same-rank d_eff=7 > 6 AND hetero-rank d_eff=5).
    g_ill = 12
    p_b_ill = np.stack(
        [
            _skewed_infonce_p_with_heavy_world(rng, k_in=k_in, p0=0.38, target_ess=6.5)
            for _ in range(g_ill)
        ],
        axis=0,
    )
    phi_b_ill = np.empty((g_ill, k_in, 7), dtype=np.float64)
    for g in range(g_ill):
        c0 = rng.standard_normal(k_in)
        c1 = rng.standard_normal(k_in)
        c2 = rng.standard_normal(k_in)
        phi_b_ill[g, :, 0] = c0
        phi_b_ill[g, :, 1] = c0 + 1.0e-7 * rng.standard_normal(k_in)
        phi_b_ill[g, :, 2] = c1
        phi_b_ill[g, :, 3] = c1 - 1.0e-7 * rng.standard_normal(k_in)
        phi_b_ill[g, :, 4] = c2
        phi_b_ill[g, :, 5] = 0.5 * c0 + 0.5 * c2 + 1.0e-6 * rng.standard_normal(k_in)
        phi_b_ill[g, :, 6] = rng.standard_normal(k_in)
    idx_bi, w_bi = randomized_moment_compress_batch(
        p_b_ill, phi_b_ill, k_tgt, seed=7422, rank_cap_mode=True
    )
    es_bi, _ = compute_compression_ess_stats(idx_bi, w_bi)
    for g in range(g_ill):
        _assert_compression_invariants(
            p_b_ill[g], phi_b_ill[g], idx_bi[g], w_bi[g], k_tgt, tol_moment=1.0e-10
        )
        assert float(np.max(w_bi[g])) <= 1.0 / float(k_tgt - 8 + 1) + 1.0e-12
        assert float(es_bi[g]) >= float(k_tgt - 8 + 1) - 1.0e-9

    # Part 2: Forced early-exit verification across ALL 3 paths (1D, same_r batch, hetero batch).
    orig_bf1d = bc._box_flight_1d
    retry_calls: list[dict[str, object]] = []

    # 2a) _compress_box_split_1d: simulate attempt 1 exiting early on max_refactors with n_ones+n_f > k_tgt.
    call_cnt = {"n": 0}

    def _early_then_real_bf1d(
        M_act: np.ndarray,
        idx_in: np.ndarray,
        u_in: np.ndarray,
        cap_ones: int,
        rng_in: np.random.Generator,
        tol: float,
        *,
        force_qr: bool = False,
        permute_cols: bool = False,
        refactor_mult: int = 1,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        call_cnt["n"] += 1
        if call_cnt["n"] == 1:
            # Simulate early max_refactors exit after locking 0 slots (exact martingale state).
            return np.empty(0, dtype=np.intp), idx_in.copy(), u_in.copy()
        retry_calls.append(
            {
                "force_qr": force_qr,
                "permute_cols": permute_cols,
                "refactor_mult": refactor_mult,
            }
        )
        return orig_bf1d(
            M_act,
            idx_in,
            u_in,
            cap_ones,
            rng_in,
            tol,
            force_qr=force_qr,
            permute_cols=permute_cols,
            refactor_mult=refactor_mult,
        )

    p_f = _skewed_infonce_p_with_heavy_world(rng, k_in=k_in, p0=0.35, target_ess=8.0)
    phi_f = rng.standard_normal((k_in, 3))
    bc._box_flight_1d = _early_then_real_bf1d  # type: ignore[assignment]
    try:
        idx_r1, w_r1 = randomized_moment_compress_1d(p_f, phi_f, k_tgt, rng, rank_cap_mode=True)
    finally:
        bc._box_flight_1d = orig_bf1d  # type: ignore[assignment]
    assert len(retry_calls) == 1
    assert retry_calls[0] == {"force_qr": True, "permute_cols": True, "refactor_mult": 2}
    _assert_compression_invariants(p_f, phi_f, idx_r1, w_r1, k_tgt, tol_moment=1.0e-11)
    assert float(np.max(w_r1)) <= 1.0 / 29.0 + 1.0e-12
    assert float(compute_compression_ess_stats(idx_r1, w_r1)[0]) >= 29.0 - 1.0e-9

    # 2b) _compress_batch_box_split_same_r and _compress_batch_box_split_hetero_band:
    # simulate _batch_box_flight_np exiting early with n_ones + n_f > k_tgt!
    orig_bbf = bc._batch_box_flight_np
    retry_calls.clear()

    def _recording_bf1d(
        M_act: np.ndarray,
        idx_in: np.ndarray,
        u_in: np.ndarray,
        cap_ones: int,
        rng_in: np.random.Generator,
        tol: float,
        *,
        force_qr: bool = False,
        permute_cols: bool = False,
        refactor_mult: int = 1,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        retry_calls.append(
            {
                "force_qr": force_qr,
                "permute_cols": permute_cols,
                "refactor_mult": refactor_mult,
            }
        )
        return orig_bf1d(
            M_act,
            idx_in,
            u_in,
            cap_ones,
            rng_in,
            tol,
            force_qr=force_qr,
            permute_cols=permute_cols,
            refactor_mult=refactor_mult,
        )

    def _early_bbf(
        M_b: np.ndarray,
        u_b: np.ndarray,
        cap_ones: np.ndarray,
        _rng_in: np.random.Generator,
        _tol: float,
        *,
        r_per_root: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        del r_per_root
        b_sz = int(M_b.shape[0])
        max_cap = max(1, int(np.max(cap_ones))) if b_sz > 0 else 1
        return (
            np.full((b_sz, max_cap), -1, dtype=np.intp),
            np.zeros(b_sz, dtype=np.intp),
            u_b.copy(),
            np.ones(b_sz, dtype=bool),
        )

    b_sz = 6
    P_sr = np.stack([_sharp_weights(rng, k_in, scale=2.0) for _ in range(b_sz)], axis=0)
    M_sr = np.empty((b_sz, k_in, 4), dtype=np.float64)
    M_sr[:, :, 0] = 1.0
    M_sr[:, :, 1:] = rng.standard_normal((b_sz, k_in, 3))
    M_het = [
        np.vstack([np.ones((1, k_in)), rng.standard_normal((1 + (b % 3), k_in))])
        for b in range(b_sz)
    ]

    bc._batch_box_flight_np = _early_bbf  # type: ignore[assignment]
    bc._box_flight_1d = _recording_bf1d  # type: ignore[assignment]
    try:
        idx_sr, w_sr, ok_sr = _compress_batch_box_split_same_r(
            P_sr, M_sr, k_tgt, rng, 1.0e-12, rank_cap_mode=True
        )
        assert bool(np.all(ok_sr))
        assert len(retry_calls) == b_sz
        assert all(
            c == {"force_qr": True, "permute_cols": True, "refactor_mult": 2} for c in retry_calls
        )
        for b in range(b_sz):
            _assert_compression_invariants(
                P_sr[b], M_sr[b, :, 1:], idx_sr[b], w_sr[b], k_tgt, tol_moment=1.0e-11
            )
            assert float(np.max(w_sr[b])) <= 1.0 / 29.0 + 1.0e-12
            assert float(compute_compression_ess_stats(idx_sr[b], w_sr[b])[0]) >= 29.0 - 1.0e-9

        retry_calls.clear()
        idx_ht, w_ht, ok_ht = _compress_batch_box_split_hetero_band(
            P_sr, M_het, k_tgt, rng, 1.0e-12, rank_cap_mode=True
        )
        assert bool(np.all(ok_ht))
        assert len(retry_calls) == b_sz
        assert all(
            c == {"force_qr": True, "permute_cols": True, "refactor_mult": 2} for c in retry_calls
        )
        for b in range(b_sz):
            rb = int(M_het[b].shape[0])
            k0_b = k_tgt - rb + 1
            _assert_compression_invariants(
                P_sr[b], M_het[b][1:].T, idx_ht[b], w_ht[b], k_tgt, tol_moment=1.0e-11
            )
            assert float(np.max(w_ht[b])) <= 1.0 / float(k0_b) + 1.0e-12
            assert float(compute_compression_ess_stats(idx_ht[b], w_ht[b])[0]) >= float(k0_b) - 1e-9
    finally:
        bc._batch_box_flight_np = orig_bbf  # type: ignore[assignment]
        bc._box_flight_1d = orig_bf1d  # type: ignore[assignment]

    # Part 3: Unbiasedness across 1,000 forced mid-flight early-exit retries (zero selection bias).
    n_mc = 1000
    k_mc = 48
    p_mc = np.full(k_mc, (1.0 - 0.35) / float(k_mc - 1), dtype=np.float64)
    p_mc[0] = 0.35
    phi_mc = rng.standard_normal((k_mc, 3))
    M_mc = np.vstack([np.ones((1, k_mc)), bc._normalize_features_1d(phi_mc).T])
    acc = np.zeros(k_mc, dtype=np.float64)
    sq = np.zeros(k_mc, dtype=np.float64)

    def _partial_then_retry_bf1d(
        M_act: np.ndarray,
        idx_in: np.ndarray,
        u_in: np.ndarray,
        cap_ones: int,
        rng_in: np.random.Generator,
        tol: float,
        *,
        force_qr: bool = False,
        permute_cols: bool = False,
        refactor_mult: int = 1,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not force_qr:
            # Lock at most 3 ones on attempt 1 so attempt 2 MUST continue from live martingale state!
            return orig_bf1d(M_act, idx_in, u_in, min(3, cap_ones), rng_in, tol)
        return orig_bf1d(
            M_act,
            idx_in,
            u_in,
            cap_ones,
            rng_in,
            tol,
            force_qr=force_qr,
            permute_cols=permute_cols,
            refactor_mult=refactor_mult,
        )

    bc._box_flight_1d = _partial_then_retry_bf1d  # type: ignore[assignment]
    try:
        ar_mc = np.arange(k_mc, dtype=np.intp)
        for _ in range(n_mc):
            si, sw = bc._compress_box_split_1d(
                M_mc, ar_mc, p_mc, k_tgt, rng, 1.0e-12, rank_cap_mode=True
            )
            assert float(np.max(sw)) <= 1.0 / 29.0 + 1.0e-12
            p_t = np.bincount(si, weights=sw, minlength=k_mc)
            acc += p_t
            sq += p_t * p_t
    finally:
        bc._box_flight_1d = orig_bf1d  # type: ignore[assignment]
    pm = acc / n_mc
    pse = np.sqrt(np.maximum(sq / n_mc - pm * pm, 0.0) / n_mc)
    assert bool(np.all(np.abs(pm - p_mc) < 3.5 * pse + 1.0e-13))


def test_wave78a_theorem115_residual_cv_unbiased_and_variance_reduction() -> None:
    """Lean Theorem #115: opt-in finite-bank paired settlement residual CV across search & BFE."""
    from types import SimpleNamespace

    from hydra3_v8 import _runtime as rt
    from hydra3_v8 import blind_fork_eval as bfe
    from hydra3_v8 import search_v8_tpu as sv8

    # 1) Config, CLI, summary metadata, and Blind-Fork override validation.
    cfg_def = sv8.V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st")
    assert cfg_def.use_residual_cv is False
    cfg_def.validate()
    cfg_cv = sv8.V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", use_residual_cv=True)
    assert cfg_cv.use_residual_cv is True
    cfg_cv.validate()
    ap = sv8.build_arg_parser()
    assert ap.parse_args(["--cand-ckpt", "a.st", "--opp-ckpt", "b.st"]).use_residual_cv is False
    assert (
        ap.parse_args(
            ["--cand-ckpt", "a.st", "--opp-ckpt", "b.st", "--use-residual-cv"]
        ).use_residual_cv
        is True
    )
    assert (
        ap.parse_args(
            ["--cand-ckpt", "a.st", "--opp-ckpt", "b.st", "--no-use-residual-cv"]
        ).use_residual_cv
        is False
    )
    bfe._validate_cfg_override_keys({"use_residual_cv": True})
    bfe._validate_cfg_override_keys({"use_residual_cv": False, "seb_lam": 0.5})
    summ_cv = rt.build_v8_summary_dict(
        {"arena_pl_raw": 0.0},
        sv8.V8SearchTelemetry().to_dict(),
        cfg_cv,
        vgrp_path=Path("vgrp.bin"),
        portfolio_paths=("a.st",),
        infonce_use_physics=False,
        b2_bias=0.0,
    )
    assert summ_cv["search_use_residual_cv"] is True

    # 2) Per-action settlement control helper parity & exact u4_payoff scale.
    rng = np.random.default_rng(7801)
    k_prop, k_w = 64, 32
    k0 = k_w // 2
    sl_1 = np.array([[4, 10, 22, 33]], dtype=np.int32)
    phys_1 = np.zeros((1, k_prop, 3, 4), dtype=np.uint32)
    tok_1 = np.zeros((1, 39, 128), dtype=np.float32)
    tok_1[0, 34:38, 12] = np.array([28000.0, 33500.0, 22500.0, 16000.0], dtype=np.float32) / 1e5
    tok_1[0, 35, 4] = 1.0
    tok_1[0, 38, 7] = 0.78
    tok_1[0, 38, 12] = 1.0 / 8.0
    tok_1[0, 38, 13] = 1.0 / 4.0
    ron_probs = (0.30, 0.14, 0.22, 0.06)
    for k in range(k_prop):
        for m_i, p_r in enumerate(ron_probs):
            face = int(sl_1[0, m_i])
            for o in range(3):
                if rng.random() < p_r:
                    if face < 32:
                        phys_1[0, k, o, 1] |= np.uint32(1 << face)
                    else:
                        phys_1[0, k, o, 2] |= np.uint32(1 << (2 + (face - 32)))
                    phys_1[0, k, o, 3] = _pack_w3_mean_bp(int(rng.choice([320, 640, 1280, 2000])))

    ctrl_helper = compute_per_action_settlement_control_np(phys_1, tok_1, sl_1)
    _, ctrl_from_diff = build_action_diff_compression_features_np(phys_1, tok_1, sl_1)
    assert np.array_equal(ctrl_helper, ctrl_from_diff)
    assert ctrl_helper.shape == (1, k_prop, 4) and ctrl_helper.dtype == np.float64
    ctrl_pad = compute_per_action_settlement_control_np(
        phys_1, tok_1, np.array([[4, -1, 34, 22]], dtype=np.int32)
    )
    assert np.all(ctrl_pad[:, :, 1] == 0.0) and np.all(ctrl_pad[:, :, 2] == 0.0)

    # Skewed posterior on K_prop=64 with correlated rollout payoff Y = mu0 + C + noise.
    lw_1 = (rng.standard_normal((1, k_prop)) * 1.4).astype(np.float64)
    p_norm_1, _, _ = rt._softmax_valid_p_norm_np(np.ones((1, k_prop), dtype=np.uint8), lw_1, 1.0)
    p_true = p_norm_1[0]
    c_bank = ctrl_helper[0]  # [k_prop, 4]
    y_bank = (
        np.array([0.24, 0.18, 0.21, 0.15], dtype=np.float64)[None, :]
        + c_bank
        + 0.08 * rng.standard_normal((k_prop, 4))
    )
    exact_c_mean = p_true @ c_bank  # [4]
    exact_y_mean = p_true @ y_bank  # [4]

    # 3) 2,000 randomized draws across vdc, box_split_cube, and rank_cube.
    n_mc = 2000
    worlds_1 = np.zeros((1, k_prop, 4, 37), dtype=np.uint8)
    for k in range(k_prop):
        worlds_1[0, k, 0, 0] = k
        worlds_1[0, k, 3, :34] = (k % 3) + 1
    worlds_mc = np.broadcast_to(worlds_1, (n_mc, k_prop, 4, 37)).copy()
    wv_mc = np.ones((n_mc, k_prop), dtype=np.uint8)
    lw_mc = np.broadcast_to(lw_1, (n_mc, k_prop)).copy()
    phys_mc = np.broadcast_to(phys_1, (n_mc, k_prop, 3, 4))
    tok_mc = np.broadcast_to(tok_1, (n_mc, 39, 128))
    sl_mc = np.broadcast_to(sl_1, (n_mc, 4))
    lp_zero = np.zeros((4,), dtype=np.float64)

    for mode in ("vdc", "box_split_cube", "rank_cube"):
        cv_ctx: dict[str, object] = {}
        s2_ctx: dict[str, object] = {}
        if mode == "vdc":
            rmeta: dict[str, np.ndarray] = {}
            w_o, _, _ = rt.infonce_systematic_resample_np(
                worlds_mc, wv_mc, lw_mc, k_w, 1.0, 7802, resample_meta_out=rmeta
            )
            rt._populate_residual_cv_ctx_np(
                cv_ctx,
                rmeta["p_norm"],
                rmeta["has_valid"],
                np.broadcast_to(ctrl_helper, (n_mc, k_prop, 4)),
                rmeta["chosen_idx"],
                sl_mc,
            )
            wt_o = np.full((n_mc, k_w), 1.0 / float(k_w), dtype=np.float64)
            sel_idx = rmeta["chosen_idx"]
        else:
            is_rc = mode == "rank_cube"
            w_o, _, wt_o, _ = rt.cube_compress_two_stage_packed_np(
                worlds_mc,
                wv_mc,
                lw_mc,
                phys_mc,
                tok_mc,
                k_w,
                7803 if is_rc else 7804,
                temp=1.0,
                shortlist_tile_faces=sl_mc,
                rank_cap_mode=is_rc,
                use_action_diff_features=is_rc,
                stage2_ctx_out=s2_ctx if is_rc else None,
                residual_cv_ctx_out=cv_ctx,
            )
            sel_idx = w_o[:, :, 0, 0].astype(np.int32)

        c_mean_mc = np.asarray(cv_ctx["ctrl_bank_mean"], dtype=np.float64)
        c_sel_mc = np.asarray(cv_ctx["ctrl_sel"], dtype=np.float64)
        assert c_mean_mc.shape == (n_mc, 4) and c_sel_mc.shape == (n_mc, k_w, 4)

        # Exact 0.00e+00 error when Y == C (Theorem #115 exact control identity).
        for g_chk in (0, 1, n_mc - 1):
            c_m_g = c_mean_mc[g_chk]
            c_w_g = c_sel_mc[g_chk].T
            dec_exact = sv8.select_v8_search_action(
                lp_zero, c_w_g, wt_o[g_chk], 0.0, ctrl_bank_mean=c_m_g, ctrl_worlds=c_w_g
            )
            assert float(np.max(np.abs(dec_exact.q_bar - c_m_g))) == 0.0
            assert dec_exact.crn_se == 0.0
            # Stage-0 prefix also achieves exact 0.00e+00 error when Y == C.
            dec_s0 = sv8.select_v8_search_action(
                lp_zero,
                c_w_g[:, :k0],
                wt_o[g_chk, :k0],
                0.0,
                ctrl_bank_mean=c_m_g,
                ctrl_worlds=c_w_g[:, :k0],
            )
            assert float(np.max(np.abs(dec_s0.q_bar - c_m_g))) == 0.0

        # Vectorized 2,000-draw evaluation matching select_v8_search_action exactly.
        p_w_mc = wt_o / np.sum(wt_o, axis=1, keepdims=True)
        y_sel_mc = y_bank[sel_idx]  # [n_mc, k_w, 4]
        q_raw_mc = np.einsum("gk,gkm->gm", p_w_mc, y_sel_mc)
        q_cv_mc = c_mean_mc + np.einsum("gk,gkm->gm", p_w_mc, y_sel_mc - c_sel_mc)

        # Cross-check scalar select_v8_search_action matches vectorized q_cv_mc bit-tightly.
        dec_0 = sv8.select_v8_search_action(
            lp_zero,
            y_sel_mc[0].T,
            wt_o[0],
            0.0,
            ctrl_bank_mean=c_mean_mc[0],
            ctrl_worlds=c_sel_mc[0].T,
        )
        assert np.allclose(dec_0.q_bar, q_cv_mc[0], atol=1.0e-14, rtol=0.0)

        # Theorem #115 unbiasedness: |E[Q_hat(a)] - E_p[Y(a)]| < 3 SE for every action a.
        # Under vdc, exact p_norm from infonce_systematic_resample_np matches p_true to 1e-15.
        target_y = (
            np.asarray(cv_ctx["p_norm"], dtype=np.float64)[0] @ y_bank
            if mode == "vdc"
            else exact_y_mean
        )
        mu_cv = np.mean(q_cv_mc, axis=0)
        se_cv = np.std(q_cv_mc, axis=0, ddof=1) / math.sqrt(float(n_mc))
        assert bool(np.all(np.abs(mu_cv - target_y) < 3.0 * se_cv + 1.0e-12)), (
            f"{mode}: bias={mu_cv - target_y}, 3*se={3.0 * se_cv}"
        )

        # Paired action-difference variance reduction & rank_cube exact sanity identity.
        d_raw = q_raw_mc[:, 0] - q_raw_mc[:, 1]
        d_cv = q_cv_mc[:, 0] - q_cv_mc[:, 1]
        if mode in ("vdc", "box_split_cube"):
            var_raw = float(np.var(d_raw, ddof=1))
            var_cv = float(np.var(d_cv, ddof=1))
            assert var_cv < 0.5 * var_raw, f"{mode}: var_cv={var_cv} not << var_raw={var_raw}"
        else:
            # rank_cube preserves C_a - C_b pathwise => Q_hat_cv(a) - Q_hat_cv(b) == Q_raw(a) - Q_raw(b)!
            assert float(np.max(np.abs(d_cv - d_raw))) < 1.0e-11
            # Common-mode C_0 variance is still eliminated on individual Q_hat(a)!
            assert float(np.var(q_cv_mc[:, 0], ddof=1)) < 0.5 * float(
                np.var(q_raw_mc[:, 0], ddof=1)
            )

            # Also verify Stage-2 survivor recompression keeps ctrl_sel aligned and exact pair diff!
            surv_cols = np.broadcast_to(np.array([[1, 2]], dtype=np.int32), (8, 2))
            w_s2 = w_o[:8].copy()
            wv_s2 = np.ones((8, k_w), dtype=np.uint8)
            wt_s2 = wt_o[:8].copy()
            csel_s2 = c_sel_mc[:8].copy()
            rt.recompress_rank_cube_stage2_survivors_np(
                s2_ctx,
                w_s2,
                wv_s2,
                wt_s2,
                global_roots=list(range(8)),
                local_roots=list(range(8)),
                survivor_cols=surv_cols,
                ctrl_sel=csel_s2,
            )
            idx_s2 = w_s2[:, :, 0, 0].astype(np.int32)
            assert np.array_equal(csel_s2[:, k0:, :], ctrl_helper[0][idx_s2[:, k0:]])
            y_s2 = y_bank[idx_s2]
            for g_i in range(8):
                pw2 = wt_s2[g_i, k0:] / float(np.sum(wt_s2[g_i, k0:]))
                raw_pair = float(pw2 @ (y_s2[g_i, k0:, 1] - y_s2[g_i, k0:, 2]))
                cv_pair = float(
                    (c_mean_mc[g_i, 1] - c_mean_mc[g_i, 2])
                    + pw2
                    @ (
                        (y_s2[g_i, k0:, 1] - csel_s2[g_i, k0:, 1])
                        - (y_s2[g_i, k0:, 2] - csel_s2[g_i, k0:, 2])
                    )
                )
                assert abs(cv_pair - raw_pair) < 1.0e-11

    # 4) Non-discard shortlist actions (Pon / Pass) receive exact 0.0 control (zero-bias no-op).
    desc_mix = np.full((1, 8, 16), -1, dtype=np.int32)
    desc_mix[0, 0, rt.DESC_COL_KIND] = rt.KIND_DISCARD
    desc_mix[0, 0, rt.DESC_COL_PRIMARY_FACE] = 4
    desc_mix[0, 1, rt.DESC_COL_KIND] = rt.KIND_PON
    desc_mix[0, 1, rt.DESC_COL_PRIMARY_FACE] = 4
    desc_mix[0, 2, rt.DESC_COL_KIND] = rt.KIND_RIICHI_DISCARD
    desc_mix[0, 2, rt.DESC_COL_PRIMARY_FACE] = 22
    desc_mix[0, 3, rt.DESC_COL_KIND] = 0  # Pass
    desc_mix[0, 3, rt.DESC_COL_PRIMARY_FACE] = -1
    h_cands_mix = [np.array([0, 1, 2, 3], dtype=np.int32)]
    sl_mix = rt.extract_shortlist_tile_faces_np(desc_mix, h_cands_mix, max_m=4)
    assert sl_mix.tolist() == [[4, 22]]
    cv_ctx_mix = {
        "ctrl_bank_mean": np.array([[-0.35, -0.12]], dtype=np.float64),
        "ctrl_sel": np.full((1, 4, 2), -0.25, dtype=np.float64),
        "sl_faces": sl_mix,
    }
    aligned = rt.align_residual_cv_to_candidates_np(cv_ctx_mix, desc_mix, h_cands_mix)
    assert aligned is not None
    c_m_l, c_s_l = aligned
    assert c_m_l[0].tolist() == [-0.35, 0.0, -0.12, 0.0]
    assert np.all(c_s_l[0][1] == 0.0) and np.all(c_s_l[0][3] == 0.0)
    assert np.all(c_s_l[0][0] == -0.25) and np.all(c_s_l[0][2] == -0.25)

    # 5) End-to-end sample_hard_worlds + blind_fork_eval._eval_config_on_bank wiring & zero-change OFF.
    phys_calls = {"n": 0}

    class _MockCvMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: object, sb_list: list[bytes], *_a: object, **kw: object
        ) -> dict[str, object]:
            gn = len(sb_list)
            kk = int(kw["K"])  # type: ignore[arg-type]
            return {
                "worlds_4x37": np.broadcast_to(worlds_1[:, :kk], (gn, kk, 4, 37)).copy(),
                "world_valid": np.ones((gn, kk), dtype=np.uint8),
                "log_lik_delta": np.broadcast_to(lw_1[:, :kk], (gn, kk)).copy(),
            }

        def compute_world_physics_batch(
            self, _sp: object, sb_list: list[bytes], w_in: np.ndarray, *_a: object
        ) -> np.ndarray:
            phys_calls["n"] += 1
            gn = len(sb_list)
            kk = int(w_in.shape[1])
            if kk == k_prop:
                return np.broadcast_to(phys_1, (gn, kk, 3, 4)).copy()
            idx_w = w_in[:, :, 0, 0].astype(np.intp)
            return phys_1[0][idx_w].copy()

    # Verify use_residual_cv=False makes ZERO extra physics calls on sqmc_stage0 vdc and returns
    # bit-exact identical (worlds, wv, weights) when use_residual_cv=True!
    cfg_vdc_off = sv8.V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=k_w,
        k_prop=k_prop,
        sqmc_stage0=True,
        resampler="vdc",
        use_residual_cv=False,
    )
    cfg_vdc_on = sv8.V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=k_w,
        k_prop=k_prop,
        sqmc_stage0=True,
        resampler="vdc",
        use_residual_cv=True,
    )
    phys_calls["n"] = 0
    w_off, wv_off, wt_off = rt.sample_hard_worlds(
        cfg=cfg_vdc_off,
        mext=_MockCvMext(),
        sp="SP",
        telemetry=sv8.V8SearchTelemetry(),
        b2_logit_bias=0.0,
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=[b"R0"],
        tok_h=tok_1,
        b1_h=None,
        b2_h=None,
        enc_h=None,
        seed_u64=7810,
        shortlist_tile_faces=sl_1,
    )
    assert phys_calls["n"] == 0
    cv_shw: dict[str, object] = {}
    w_on, wv_on, wt_on = rt.sample_hard_worlds(
        cfg=cfg_vdc_on,
        mext=_MockCvMext(),
        sp="SP",
        telemetry=sv8.V8SearchTelemetry(),
        b2_logit_bias=0.0,
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=[b"R0"],
        tok_h=tok_1,
        b1_h=None,
        b2_h=None,
        enc_h=None,
        seed_u64=7810,
        shortlist_tile_faces=sl_1,
        residual_cv_ctx=cv_shw,
    )
    assert phys_calls["n"] == 1
    assert np.array_equal(w_off, w_on)
    assert np.array_equal(wv_off, wv_on)
    assert np.array_equal(wt_off, wt_on)
    assert np.allclose(np.asarray(cv_shw["ctrl_bank_mean"])[0], exact_c_mean, atol=1.0e-12)
    assert np.array_equal(
        np.asarray(cv_shw["ctrl_sel"])[0], c_bank[w_on[0, :, 0, 0].astype(np.intp)]
    )

    # End-to-end blind_fork_eval._eval_config_on_bank smoke check (vdc + seb_lam=0.5 & rank_cube).
    desc_b = np.full((1, 32, 16), -1, dtype=np.int32)
    for m_i, f_i in enumerate(sl_1[0].tolist()):
        desc_b[0, m_i, rt.DESC_COL_KIND] = rt.KIND_DISCARD
        desc_b[0, m_i, rt.DESC_COL_PRIMARY_FACE] = f_i
    aids_b = np.zeros((1, 32), dtype=np.int32)
    aids_b[0, :4] = [10, 11, 12, 13]
    logits_b = np.full((1, 32), -9.0, dtype=np.float32)
    logits_b[0, :4] = [1.0, 0.9, 0.85, 0.8]
    bank_b = {
        "tok_pub": tok_1,
        "desc_bk": desc_b,
        "legal_counts": np.array([4], dtype=np.int32),
        "cand_actions": aids_b,
        "opp_riichi": np.array([[True, False, False]], dtype=bool),
        "w_true": worlds_1[:, 0].copy(),
        "w_true_valid": np.array([1], dtype=np.uint8),
        "phys_true": phys_1[:, 0].copy(),
    }
    actor_b = {
        "action_logits": logits_b,
        "b1_probs": np.full((1, 4, 37), 0.25, dtype=np.float32),
        "b2_wait_probs": np.full((1, 3, 34), 0.1, dtype=np.float32),
        "b2_danger_probs": np.full((1, 3, 34), 0.15, dtype=np.float32),
    }

    class _FakeRolloutSP:
        num_slots = 2

        def __init__(self) -> None:
            self._lu = np.zeros((1,), dtype=np.float32)
            self._n = 0

        def load_stage2_wave_ragged(
            self,
            _sid: int,
            _sb: list[bytes],
            w_arr: np.ndarray,
            _prl: np.ndarray,
            pca: np.ndarray,
            **_kw: object,
        ) -> int:
            k_cur = int(w_arr.shape[1])
            out_u = np.empty((int(pca.size), k_cur), dtype=np.float32)
            for p_i, act_id in enumerate(np.asarray(pca, dtype=np.int32).tolist()):
                col_a = int(act_id) - 10
                idx_loc = w_arr[0, :, 0, 0].astype(np.intp)
                out_u[p_i] = y_bank[idx_loc, col_a].astype(np.float32)
            self._lu = out_u.ravel()
            self._n = int(self._lu.size)
            return 0

        def get_slot_views(self, _sid: int) -> dict[str, np.ndarray]:
            return {
                "latched": np.ones((self._n,), dtype=np.uint8),
                "active": np.zeros((self._n,), dtype=np.uint8),
                "leaf_util": self._lu,
            }

    mod_b = SimpleNamespace(
        hero_meta={},
        infonce_meta=None,
        infonce_jit=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        root_jit=lambda *_a: {},
        hero_fwd_p=None,
        b2_is_nwm=False,
        portfolio_cfgs=("p0",),
        portfolio_infs=(None,),
        jits_by_cfg={"p0": {32: lambda *_a: None}},
        pub_splits={32: (0, 0)},
        rollout_buckets=(32, 64, 128),
        wave_cap=128,
        is_cpu=True,
        sb_actor_jit=lambda *_a: {},
    )
    base_b = sv8.V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="__offline__",
        k_worlds=k_w,
        k_prop=k_prop,
        sqmc_stage0=True,
        seq_halving=True,
        tau=0.0,
        margin_thr=5.0,
    )
    u4_arena = np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32)
    acts_vdc_cv, diag_vdc_cv = bfe._eval_config_on_bank(
        "vdc_cv_seb",
        {"resampler": "vdc", "use_residual_cv": True, "seb_lam": 0.5},
        base_b,
        bank_b,
        [b"R0"],
        actor_b,
        mod_b,
        _MockCvMext(),
        _FakeRolloutSP(),
        u4_arena,
    )
    assert diag_vdc_cv["use_residual_cv"] is True
    assert int(acts_vdc_cv[0]) in (10, 11, 12, 13)

    # rank_cube with seq_halving=True: use_residual_cv=True vs False pick identical winner!
    acts_rc_off, diag_rc_off = bfe._eval_config_on_bank(
        "rc_off",
        {"resampler": "rank_cube", "use_residual_cv": False},
        base_b,
        bank_b,
        [b"R0"],
        actor_b,
        mod_b,
        _MockCvMext(),
        _FakeRolloutSP(),
        u4_arena,
    )
    acts_rc_on, diag_rc_on = bfe._eval_config_on_bank(
        "rc_on",
        {"resampler": "rank_cube", "use_residual_cv": True},
        base_b,
        bank_b,
        [b"R0"],
        actor_b,
        mod_b,
        _MockCvMext(),
        _FakeRolloutSP(),
        u4_arena,
    )
    assert diag_rc_off["use_residual_cv"] is False
    assert diag_rc_on["use_residual_cv"] is True
    assert np.array_equal(acts_rc_off, acts_rc_on)

    # End-to-end V8SearchEngine (single-cohort & merged-cohort) under rank_cube + seq_halving.
    class _FakeEvalPool:
        def get_hero_state_bytes_and_actions(
            self, _c: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            gn = int(slots.size)
            return [f"E{i}".encode() for i in range(gn)], np.broadcast_to(aids_b, (gn, 32)).copy()

    def _run_eng_pair(use_cv_flag: bool) -> tuple[np.ndarray, list[np.ndarray]]:
        cfg_e = sv8.V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=k_w,
            k_prop=k_prop,
            seq_halving=True,
            resampler="rank_cube",
            use_residual_cv=use_cv_flag,
            tau=0.0,
            margin_thr=5.0,
        )
        eng_e = sv8.V8SearchEngine(
            cfg=cfg_e,
            mext=_MockCvMext(),
            eval_pool=_FakeEvalPool(),
            sp=_FakeRolloutSP(),
            root_actor_fn=lambda tok_in, *_a: {
                "action_logits": np.broadcast_to(logits_b, (int(tok_in.shape[0]), 32)).copy(),
                "b1_probs": np.full((int(tok_in.shape[0]), 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((int(tok_in.shape[0]), 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=(None,),
            portfolio_rollout_jits=({32: lambda *_a: None},),
            pub_splits={32: (0, 0)},
            rollout_buckets=(32, 64, 128),
            wave_cap=128,
            u4_payoff=u4_arena,
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
            hero_buckets=(2, 4),
        )
        prep_e = {
            "n_hero": 1,
            "hero_tok_pad128_u16": tok_1,
            "hero_events_u32": np.zeros((1, 4), dtype=np.uint32),
            "hero_event_lens": np.array([0], dtype=np.int32),
            "hero_desc_bk": desc_b,
            "hero_legal_counts": np.array([4], dtype=np.int32),
        }
        try:
            c_single = eng_e.select_cohort_actions(0, prep_e)
            c_merged = eng_e.select_merged_cohort_actions([(0, prep_e), (1, prep_e)])
            return c_single, c_merged
        finally:
            eng_e.close()

    eng_s_off, eng_m_off = _run_eng_pair(False)
    eng_s_on, eng_m_on = _run_eng_pair(True)
    assert np.array_equal(eng_s_off, eng_s_on)
    assert all(np.array_equal(a, b) for a, b in zip(eng_m_off, eng_m_on))


def test_wave82c_theorem67_cube_stage_prefix_guards() -> None:
    """Lean Theorem #67: fail fast when cube resamplers truncate a sorted K//2 stage prefix."""
    from hydra3_v8 import _runtime as rt
    from hydra3_v8 import search_v8_tpu as sv8

    for mode in ("box_split_cube", "rank_cube"):
        with pytest.raises(ValueError, match="Thm #67"):
            sv8.V8SearchConfig(
                cand_ckpt="a.st",
                opp_ckpt="b.st",
                resampler=mode,
                k_worlds=64,
                seq_halving=True,
                shortlist_m=5,
            ).validate()
        with pytest.raises(ValueError, match="Thm #67"):
            sv8.V8SearchConfig(
                cand_ckpt="a.st",
                opp_ckpt="b.st",
                resampler=mode,
                k_worlds=128,
                adaptive_k=True,
                adaptive_k_min=32,
            ).validate()

        sv8.V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            resampler=mode,
            k_worlds=64,
            seq_halving=True,
            shortlist_m=4,
        ).validate()
        sv8.V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            resampler=mode,
            k_worlds=64,
            seq_halving=False,
            shortlist_m=6,
        ).validate()
        sv8.V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            resampler=mode,
            k_worlds=64,
            adaptive_k=True,
            adaptive_k_min=32,
        ).validate()

    # Legacy cube_compress=True alias resolves to box_split_cube and enforces identical Thm #67 guards.
    with pytest.raises(ValueError, match="Thm #67"):
        sv8.V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            cube_compress=True,
            k_worlds=64,
            seq_halving=True,
            shortlist_m=5,
        ).validate()
    with pytest.raises(ValueError, match="Thm #67"):
        sv8.V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            cube_compress=True,
            k_worlds=128,
            adaptive_k=True,
            adaptive_k_min=32,
        ).validate()
    sv8.V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        cube_compress=True,
        k_worlds=64,
        seq_halving=True,
        shortlist_m=4,
    ).validate()
    sv8.V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        cube_compress=True,
        k_worlds=64,
        adaptive_k=True,
        adaptive_k_min=32,
    ).validate()

    # Non-cube vdc resampler remains unrestricted under M>=5 seq_halving and small adaptive_k_min.
    sv8.V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        resampler="vdc",
        k_worlds=64,
        seq_halving=True,
        shortlist_m=6,
    ).validate()
    sv8.V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        resampler="vdc",
        k_worlds=128,
        adaptive_k=True,
        adaptive_k_min=32,
    ).validate()

    # allow_zero_k=True (k_worlds=0) bypasses world-stage guards cleanly.
    rt.validate_v8_config(
        sv8.V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            resampler="rank_cube",
            k_worlds=0,
            seq_halving=True,
            shortlist_m=6,
        ),
        sv8._VALID_OPP_TYPES,
        allow_zero_k=True,
    )


def test_wave118a_order_slots_stratified_prefix_parity_and_lean169_counterexample() -> None:
    """Lean #169: verify bit-exact parity on degenerate masks and exact prefix starvation fix."""
    # 1. Exact descending-sort starvation counterexample:
    # K=32, 24 ordinary w=0.038 (sum 0.912) + 8 rare w=0.011 (sum 0.088), total = 1.000.
    k_sz = 32
    w_ord = 0.038
    w_rare = 0.011
    weights = np.empty(k_sz, dtype=np.float64)
    rare_mask = np.zeros(k_sz, dtype=bool)
    # Interleave input indices arbitrarily so stable tie-breaking is exercised too.
    rare_src = np.array([2, 5, 9, 14, 18, 21, 27, 30], dtype=np.intp)
    rare_mask[rare_src] = True
    weights[~rare_mask] = w_ord
    weights[rare_mask] = w_rare
    assert abs(float(np.sum(weights)) - 1.0) < 1.0e-15

    # Standard descending sort (and rare_mask=None / all-False / all-True) gives 0/16 rare in prefix_16.
    desc_ref = np.argsort(-weights, kind="mergesort")
    assert np.array_equal(order_slots_stratified_prefix_np(weights, None, prefix_k=16), desc_ref)
    assert np.array_equal(
        order_slots_stratified_prefix_np(weights, np.zeros(k_sz, dtype=bool), prefix_k=16),
        desc_ref,
    )
    assert np.array_equal(
        order_slots_stratified_prefix_np(weights, np.ones(k_sz, dtype=bool), prefix_k=16),
        desc_ref,
    )
    assert int(np.sum(rare_mask[desc_ref[:8]])) == 0
    assert int(np.sum(rare_mask[desc_ref[:16]])) == 0
    assert float(np.sum(weights[desc_ref[:16]][rare_mask[desc_ref[:16]]])) == 0.0

    # Stratified prefix ordering fixes starvation across EVERY prefix 1 <= k <= 32.
    perm = order_slots_stratified_prefix_np(weights, rare_mask, prefix_k=16)
    perm_dup = order_slots_stratified_prefix_np(weights, rare_mask, prefix_k=16)
    assert np.array_equal(perm, perm_dup)
    assert perm.shape == (k_sz,)
    assert perm.dtype == np.intp
    assert len(set(perm.tolist())) == k_sz
    assert set(perm.tolist()) == set(range(k_sz))

    # Exact lossless multiset preservation: zero change to sum(w) and full-K expectation sum(w * phi).
    rng = np.random.default_rng(11801)
    phi = rng.standard_normal((k_sz, 7))
    w_ord_p = weights[perm]
    rm_ord_p = rare_mask[perm]
    assert abs(float(np.sum(w_ord_p)) - float(np.sum(weights))) < 1.0e-15
    assert float(np.max(np.abs(w_ord_p @ phi[perm] - weights @ phi))) < 1.0e-14

    # Lean #169 invariant: >= 1 rare world and rare_mass >= w_rare in EVERY prefix 1 <= k <= 32.
    for k in range(1, k_sz + 1):
        r_k = int(np.sum(rm_ord_p[:k]))
        m_k = float(np.sum(w_ord_p[:k][rm_ord_p[:k]]))
        assert r_k >= 1, f"prefix_{k} starved rare worlds"
        assert m_k >= w_rare - 1.0e-15, f"prefix_{k} rare mass {m_k} < {w_rare}"

    # Exact proportional share (25%) in prefix_8, prefix_16, and full K=32.
    assert int(np.sum(rm_ord_p[:8])) == 2
    assert int(np.sum(rm_ord_p[:16])) == 4
    assert int(np.sum(rm_ord_p[:32])) == 8

    # 2. Heterogeneous weights: heaviest positive-weight rare at slot 0, within-stratum descending.
    w_het = np.linspace(0.040, 0.032, 24, dtype=np.float64)
    w_rare_het = np.array(
        [0.005, 0.014, 0.009, 0.017, 0.006, 0.012, 0.008, 0.011], dtype=np.float64
    )
    w_full = np.empty(k_sz, dtype=np.float64)
    w_full[~rare_mask] = w_het
    w_full[rare_mask] = w_rare_het
    w_full /= float(np.sum(w_full))
    w_rare_max = float(np.max(w_full[rare_mask]))

    perm_h = order_slots_stratified_prefix_np(w_full, rare_mask, prefix_k=16)
    assert bool(rare_mask[perm_h[0]])
    assert abs(float(w_full[perm_h[0]]) - w_rare_max) < 1.0e-15
    w_h_ord = w_full[perm_h]
    rm_h_ord = rare_mask[perm_h]
    assert bool(np.all(np.diff(w_h_ord[rm_h_ord]) <= 0.0))
    assert bool(np.all(np.diff(w_h_ord[~rm_h_ord]) <= 0.0))
    for k in range(1, k_sz + 1):
        assert float(np.sum(w_h_ord[:k][rm_h_ord[:k]])) >= w_rare_max - 1.0e-15

    # 3. 2D batched parity: rows with no rare or all rare keep exact descending order; mixed stratify.
    w_2d = np.vstack([weights, w_full, weights, w_full])
    rm_2d = np.vstack(
        [
            np.zeros(k_sz, dtype=bool),
            rare_mask,
            np.ones(k_sz, dtype=bool),
            rare_mask,
        ]
    )
    perm_2d_none = order_slots_stratified_prefix_np(w_2d, None, prefix_k=16)
    assert np.array_equal(perm_2d_none, np.argsort(-w_2d, axis=1, kind="mergesort"))
    perm_2d = order_slots_stratified_prefix_np(w_2d, rm_2d, prefix_k=16)
    assert np.array_equal(perm_2d[0], np.argsort(-w_2d[0], kind="mergesort"))
    assert np.array_equal(perm_2d[1], perm_h)
    assert np.array_equal(perm_2d[2], np.argsort(-w_2d[2], kind="mergesort"))
    assert np.array_equal(perm_2d[3], perm_h)


def test_wave118a_order_slots_stratified_prefix_edge_cases_and_zero_padding() -> None:
    """Exhaustive sweep over (K, R, prefix_k), zero-weight padding, empty arrays, and validation."""
    rng = np.random.default_rng(11802)

    for k_sz in (1, 2, 7, 16, 32):
        w_base = rng.uniform(0.01, 0.05, size=k_sz)
        for r_cnt in range(k_sz + 1):
            rm = np.zeros(k_sz, dtype=bool)
            if r_cnt > 0:
                rare_idx = rng.choice(k_sz, size=r_cnt, replace=False)
                rm[rare_idx] = True
                # Force rare weights strictly below ordinary weights to stress starvation.
                w = np.where(rm, w_base * 0.2, w_base + 0.1)
            else:
                w = w_base.copy()
            for p_k in (1, 4, 8, 16, 32, 64):
                perm = order_slots_stratified_prefix_np(w, rm, prefix_k=p_k)
                assert perm.shape == (k_sz,)
                assert len(set(perm.tolist())) == k_sz
                if r_cnt == 0 or r_cnt == k_sz:
                    assert np.array_equal(perm, np.argsort(-w, kind="mergesort"))
                    continue
                p_eff = min(p_k, k_sz)
                o_cnt = k_sz - r_cnt
                expected_r_pref = min(
                    r_cnt,
                    p_eff,
                    max(1, p_eff - o_cnt, round((p_eff * r_cnt) / float(k_sz))),
                )
                assert bool(rm[perm[0]])
                assert float(w[perm[0]]) == float(np.max(w[rm]))
                assert int(np.sum(rm[perm[:p_eff]])) == expected_r_pref
                assert bool(np.all(np.diff(w[perm][rm[perm]]) <= 0.0))
                assert bool(np.all(np.diff(w[perm][~rm[perm]]) <= 0.0))

    # Zero-weight padded slots (even if flagged rare!) must stay at the tail after positive worlds.
    w_pad = np.array([0.30, 0.25, 0.20, 0.15, 0.06, 0.04, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    rm_pad = np.array([False, False, False, False, True, True, True, False, True, False])
    perm_pad = order_slots_stratified_prefix_np(w_pad, rm_pad, prefix_k=4)
    assert len(set(perm_pad.tolist())) == 10
    assert bool(np.all(w_pad[perm_pad[:6]] > 0.0))
    assert bool(np.all(w_pad[perm_pad[6:]] == 0.0))
    assert int(perm_pad[0]) == 4  # heaviest positive-weight rare slot (0.06)
    assert np.array_equal(perm_pad[6:], np.array([6, 7, 8, 9], dtype=np.intp))

    # Zero-weight-only rare slots fall back bit-exactly to standard descending sort.
    rm_zero_rare = np.array([False, False, False, False, False, False, True, True, False, False])
    assert np.array_equal(
        order_slots_stratified_prefix_np(w_pad, rm_zero_rare, prefix_k=4),
        np.argsort(-w_pad, kind="mergesort"),
    )

    # Empty shapes.
    assert order_slots_stratified_prefix_np(np.empty((0,), dtype=np.float64), None).shape == (0,)
    assert order_slots_stratified_prefix_np(
        np.empty((0, 8), dtype=np.float64), np.empty((0, 8), dtype=bool)
    ).shape == (0, 8)
    assert order_slots_stratified_prefix_np(
        np.empty((3, 0), dtype=np.float64), np.empty((3, 0), dtype=bool)
    ).shape == (3, 0)

    # Validation errors.
    with pytest.raises(ValueError, match="1D"):
        order_slots_stratified_prefix_np(np.ones((2, 2, 2)), None)
    with pytest.raises(ValueError, match="prefix_k"):
        order_slots_stratified_prefix_np(w_pad, rm_pad, prefix_k=0)
    with pytest.raises(ValueError, match="rare_mask"):
        order_slots_stratified_prefix_np(w_pad, np.zeros(5, dtype=bool))


def test_wave118a_rare_mask_wired_into_1d_batch_and_two_stage_compression() -> None:
    """Verify rare_mask wiring across 1D, batch, and two-stage compression with exact parity."""
    rng = np.random.default_rng(11803)
    g_sz, k_prop, k_tgt = 12, 192, 32

    # Construct a distribution where rare worlds have small total probability (~1.5% across 4
    # indicator features) so rank_cube puts ~28 ordinary worlds at equal 1/28 weight and pushes
    # the rare residual worlds into slots 28..31 under standard descending sort!
    p_batch = np.full((g_sz, k_prop), 1.0, dtype=np.float64)
    rare_batch = np.zeros((g_sz, k_prop), dtype=bool)
    phi_batch = np.zeros((g_sz, k_prop, 4), dtype=np.float64)
    for g in range(g_sz):
        rare_ids = np.array([3, 17, 61, 140], dtype=np.intp)
        rare_batch[g, rare_ids] = True
        p_batch[g, :] = 0.985 / float(k_prop - rare_ids.size)
        p_batch[g, rare_ids] = 0.015 / float(rare_ids.size)
        for col, r_i in enumerate(rare_ids.tolist()):
            phi_batch[g, r_i, col] = 1.0

    # 1. randomized_moment_compress_1d: bit-exact parity for None / all-False / all-True,
    # and lossless stratified placement when rare_mask is passed.
    i0_none, w0_none = randomized_moment_compress_1d(
        p_batch[0], phi_batch[0], k_tgt, 11810, rank_cap_mode=True
    )
    i0_false, w0_false = randomized_moment_compress_1d(
        p_batch[0],
        phi_batch[0],
        k_tgt,
        11810,
        rank_cap_mode=True,
        rare_mask=np.zeros(k_prop, dtype=bool),
    )
    i0_true, w0_true = randomized_moment_compress_1d(
        p_batch[0],
        phi_batch[0],
        k_tgt,
        11810,
        rank_cap_mode=True,
        rare_mask=np.ones(k_prop, dtype=bool),
    )
    assert np.array_equal(i0_none, i0_false) and np.array_equal(w0_none, w0_false)
    assert np.array_equal(i0_none, i0_true) and np.array_equal(w0_none, w0_true)
    # Standard descending sort starves prefix_16 completely (0/16 rare worlds!).
    assert int(np.sum(rare_batch[0, i0_none[:16]])) == 0

    i0_strat, w0_strat = randomized_moment_compress_1d(
        p_batch[0],
        phi_batch[0],
        k_tgt,
        11810,
        rank_cap_mode=True,
        rare_mask=rare_batch[0],
        prefix_k=16,
    )
    _assert_compression_invariants(p_batch[0], phi_batch[0], i0_strat, w0_strat, k_tgt)
    assert sorted(zip(i0_none.tolist(), w0_none.tolist())) == sorted(
        zip(i0_strat.tolist(), w0_strat.tolist())
    )
    assert bool(rare_batch[0, i0_strat[0]])
    assert int(np.sum(rare_batch[0, i0_strat[:8]])) >= 1
    assert int(np.sum(rare_batch[0, i0_strat[:16]])) >= 2

    # 2. randomized_moment_compress_batch: bit-exact parity + lossless prefix preservation.
    ib_none, wb_none = randomized_moment_compress_batch(
        p_batch, phi_batch, k_tgt, seed=11811, rank_cap_mode=True
    )
    ib_false, wb_false = randomized_moment_compress_batch(
        p_batch,
        phi_batch,
        k_tgt,
        seed=11811,
        rank_cap_mode=True,
        rare_mask=np.zeros_like(rare_batch),
    )
    assert np.array_equal(ib_none, ib_false) and np.array_equal(wb_none, wb_false)
    assert int(np.sum(rare_batch[np.arange(g_sz)[:, None], ib_none[:, :16]])) == 0

    ib_strat, wb_strat = randomized_moment_compress_batch(
        p_batch,
        phi_batch,
        k_tgt,
        seed=11811,
        rank_cap_mode=True,
        rare_mask=rare_batch,
        prefix_k=16,
    )
    for g in range(g_sz):
        _assert_compression_invariants(p_batch[g], phi_batch[g], ib_strat[g], wb_strat[g], k_tgt)
        assert sorted(zip(ib_none[g].tolist(), wb_none[g].tolist())) == sorted(
            zip(ib_strat[g].tolist(), wb_strat[g].tolist())
        )
        assert bool(rare_batch[g, ib_strat[g, 0]])
        assert int(np.sum(rare_batch[g, ib_strat[g, :16]])) == 2

    # Quiet r_eff==1 batch (pivotal path) also preserves bit-exact parity for all-False/None
    # and moves rare slots into prefix_16 when rare_mask is active.
    phi_zero = np.zeros((g_sz, k_prop, 0), dtype=np.float64)
    iq_none, wq_none = randomized_moment_compress_batch(p_batch, phi_zero, k_tgt, seed=11812)
    iq_false, wq_false = randomized_moment_compress_batch(
        p_batch, phi_zero, k_tgt, seed=11812, rare_mask=np.zeros_like(rare_batch)
    )
    assert np.array_equal(iq_none, iq_false) and np.array_equal(wq_none, wq_false)
    rare_q = np.zeros((g_sz, k_prop), dtype=bool)
    rare_q[:, 180:] = True  # tail proposal indices that pivotal outputs at the end
    iq_strat, wq_strat = randomized_moment_compress_batch(
        p_batch, phi_zero, k_tgt, seed=11812, rare_mask=rare_q, prefix_k=16
    )
    for g in range(g_sz):
        assert sorted(zip(iq_none[g].tolist(), wq_none[g].tolist())) == sorted(
            zip(iq_strat[g].tolist(), wq_strat[g].tolist())
        )
        if bool(np.any(rare_q[g, iq_none[g]])):
            assert bool(rare_q[g, iq_strat[g, 0]])

    # 3. compress_worlds_two_stage_np: payload & extra_arrays alignment + invalid-root safety.
    worlds = rng.integers(0, 4, size=(g_sz, k_prop, 4, 37), dtype=np.uint8)
    extra = rng.standard_normal((g_sz, k_prop, 3)).astype(np.float32)
    wv = np.ones((g_sz, k_prop), dtype=np.uint8)
    wv[2, :] = 0  # completely invalid root must stay zeroed safely
    log_w = np.log(p_batch)

    res_none = compress_worlds_two_stage_np(
        worlds,
        wv,
        log_w,
        phi_batch,
        k_stage0=k_tgt,
        k_stage1=k_tgt,
        seed=11813,
        extra_arrays=(extra,),
        rank_cap_mode=True,
    )
    res_false = compress_worlds_two_stage_np(
        worlds,
        wv,
        log_w,
        phi_batch,
        k_stage0=k_tgt,
        k_stage1=k_tgt,
        seed=11813,
        extra_arrays=(extra,),
        rank_cap_mode=True,
        rare_mask=np.zeros_like(rare_batch),
    )
    assert np.array_equal(res_none.idx_stage0, res_false.idx_stage0)
    assert np.array_equal(res_none.w_stage0, res_false.w_stage0)
    assert np.array_equal(res_none.idx_stage1, res_false.idx_stage1)
    assert np.array_equal(res_none.w_stage1, res_false.w_stage1)

    res_strat = compress_worlds_two_stage_np(
        worlds,
        wv,
        log_w,
        phi_batch,
        k_stage0=k_tgt,
        k_stage1=k_tgt,
        seed=11813,
        extra_arrays=(extra,),
        rank_cap_mode=True,
        rare_mask=rare_batch,
        prefix_k=16,
    )
    assert np.allclose(res_none.ess_slot_stage0, res_strat.ess_slot_stage0, atol=1.0e-12)
    assert np.allclose(res_none.ess_hidden_stage0, res_strat.ess_hidden_stage0, atol=1.0e-12)
    assert np.allclose(res_none.ess_slot_stage1, res_strat.ess_slot_stage1, atol=1.0e-12)
    assert np.allclose(res_none.ess_hidden_stage1, res_strat.ess_hidden_stage1, atol=1.0e-12)
    assert bool(np.all(res_strat.w_stage0[2] == 0.0))
    assert bool(np.all(res_strat.worlds_stage0[2] == 0))
    assert bool(np.all(res_strat.extra_stage0[0][2] == 0))

    for g in range(g_sz):
        if g == 2:
            continue
        for idx_s, w_s, wo_s, ex_s in (
            (
                res_strat.idx_stage0[g],
                res_strat.w_stage0[g],
                res_strat.worlds_stage0[g],
                res_strat.extra_stage0[0][g],
            ),
            (
                res_strat.idx_stage1[g],
                res_strat.w_stage1[g],
                res_strat.worlds_stage1[g],
                res_strat.extra_stage1[0][g],
            ),
        ):
            _assert_compression_invariants(p_batch[g], phi_batch[g], idx_s, w_s, k_tgt)
            assert bool(rare_batch[g, idx_s[0]])
            assert int(np.sum(rare_batch[g, idx_s[:16]])) == 2
            assert np.array_equal(wo_s, worlds[g, idx_s])
            assert np.array_equal(ex_s, extra[g, idx_s])

    # Validation errors on bad rare_mask shape / prefix_k.
    with pytest.raises(ValueError, match="rare_mask"):
        randomized_moment_compress_1d(p_batch[0], phi_batch[0], k_tgt, 0, rare_mask=np.zeros(4))
    with pytest.raises(ValueError, match="prefix_k"):
        randomized_moment_compress_1d(p_batch[0], phi_batch[0], k_tgt, 0, prefix_k=0)
    with pytest.raises(ValueError, match="rare_mask"):
        randomized_moment_compress_batch(p_batch, phi_batch, k_tgt, rare_mask=np.zeros((2, 2)))
    with pytest.raises(ValueError, match="prefix_k"):
        randomized_moment_compress_batch(p_batch, phi_batch, k_tgt, prefix_k=0)
    with pytest.raises(ValueError, match="rare_mask"):
        compress_worlds_two_stage_np(worlds, wv, log_w, phi_batch, rare_mask=np.zeros((2, 2)))
    with pytest.raises(ValueError, match="prefix_k"):
        compress_worlds_two_stage_np(worlds, wv, log_w, phi_batch, prefix_k=0)


def test_wave118a_hardening_phantom_dust_scale_invariance_sentinels_and_all_paths() -> None:
    """Wave-118C hardening regressions: dust snap, tiny weights, NaN/int masks, and all paths."""
    rng = np.random.default_rng(11809)

    # (a) Phantom simplex cancellation dust (<= 1e-14 relative) MUST stay at tail, NEVER slot 0.
    w_dust_only = np.array([0.4, 0.35, 0.25, 1.0e-16, 1.5e-15], dtype=np.float64)
    rm_dust_only = np.array([False, False, False, True, True], dtype=bool)
    perm_dust = order_slots_stratified_prefix_np(w_dust_only, rm_dust_only, prefix_k=4)
    assert np.array_equal(perm_dust, np.argsort(-w_dust_only, kind="mergesort"))
    assert not bool(rm_dust_only[perm_dust[0]])
    assert set(perm_dust[3:].tolist()) == {3, 4}

    w_real_plus_dust = np.array([0.45, 0.44, 0.10, 0.01, 1.0e-16], dtype=np.float64)
    rm_real_plus_dust = np.array([False, False, False, True, True], dtype=bool)
    perm_rpd = order_slots_stratified_prefix_np(w_real_plus_dust, rm_real_plus_dust, prefix_k=4)
    assert int(perm_rpd[0]) == 3  # real rare slot promoted
    assert int(perm_rpd[-1]) == 4  # phantom dust stays at tail

    w_2d_dust = np.vstack([w_dust_only, w_real_plus_dust])
    rm_2d_dust = np.vstack([rm_dust_only, rm_real_plus_dust])
    perm_2d_dust = order_slots_stratified_prefix_np(w_2d_dust, rm_2d_dust, prefix_k=4)
    assert np.array_equal(perm_2d_dust[0], perm_dust)
    assert np.array_equal(perm_2d_dust[1], perm_rpd)

    # (b) Scale invariance: tiny unnormalized positive weights [1e-20, 5e-21] still stratify!
    w_tiny = np.array([1.0e-20, 8.0e-21, 5.0e-21, 2.0e-21], dtype=np.float64)
    rm_tiny = np.array([False, False, True, True], dtype=bool)
    perm_tiny = order_slots_stratified_prefix_np(w_tiny, rm_tiny, prefix_k=2)
    assert int(perm_tiny[0]) == 2  # heaviest tiny rare (5e-21) at slot 0
    assert int(np.sum(rm_tiny[perm_tiny[:2]])) == 1
    assert np.array_equal(perm_tiny, np.array([2, 0, 3, 1], dtype=np.intp))

    # (c) NaN / -inf / -0.0 weights (even if flagged rare) stay at tail + uint8/int32 masks work.
    w_nonfin = np.array([0.5, 0.35, 0.15, np.nan, -np.inf, -0.0], dtype=np.float64)
    rm_bool = np.array([False, False, True, True, True, True], dtype=bool)
    perm_nf_b = order_slots_stratified_prefix_np(w_nonfin, rm_bool, prefix_k=3)
    perm_nf_u8 = order_slots_stratified_prefix_np(w_nonfin, rm_bool.astype(np.uint8), prefix_k=3)
    perm_nf_i32 = order_slots_stratified_prefix_np(w_nonfin, rm_bool.astype(np.int32), prefix_k=3)
    assert np.array_equal(perm_nf_b, perm_nf_u8)
    assert np.array_equal(perm_nf_b, perm_nf_i32)
    assert int(perm_nf_b[0]) == 2  # real rare 0.15 at slot 0
    assert set(perm_nf_b[:3].tolist()) == {0, 1, 2}
    assert set(perm_nf_b[3:].tolist()) == {3, 4, 5}

    # Defensive -1 sentinel & empty rare_mask guards in internal slot-order helpers.
    idx_sent = np.array([0, 1, -1, 2], dtype=np.int32)
    w_sent = np.array([0.5, 0.3, 0.15, 0.05], dtype=np.float64)
    rm_tail_true = np.array([False, False, False, True], dtype=bool)  # index -1 would wrap to True!
    out_i1, out_w1 = _apply_stratified_slot_order_1d(idx_sent, w_sent, rm_tail_true, 2)
    assert np.array_equal(out_i1, idx_sent) and np.array_equal(out_w1, w_sent)
    out_ib, out_wb = _apply_stratified_slot_order_batch(
        idx_sent[None, :], w_sent[None, :], rm_tail_true[None, :], 2
    )
    assert np.array_equal(out_ib[0], idx_sent) and np.array_equal(out_wb[0], w_sent)
    emp_i1, emp_w1 = _apply_stratified_slot_order_1d(
        idx_sent, w_sent, np.empty((0,), dtype=bool), 2
    )
    assert np.array_equal(emp_i1, idx_sent) and np.array_equal(emp_w1, w_sent)
    emp_ib, emp_wb = _apply_stratified_slot_order_batch(
        idx_sent[None, :], w_sent[None, :], np.empty((1, 0), dtype=bool), 2
    )
    assert np.array_equal(emp_ib[0], idx_sent) and np.array_equal(emp_wb[0], w_sent)

    # (d) Exercise same_r (d_eff > 6), box_split=False, valid_mask partial-support, and stage0_only.
    g_sz, k_prop, k_tgt = 8, 192, 32
    p_b = np.full((g_sz, k_prop), 1.0, dtype=np.float64)
    rare_b = np.zeros((g_sz, k_prop), dtype=bool)
    rare_ids = np.array([4, 21, 55, 111], dtype=np.intp)
    rare_b[:, rare_ids] = True
    p_b[:, :] = 0.985 / float(k_prop - rare_ids.size)
    p_b[:, rare_ids] = 0.015 / float(rare_ids.size)

    # d1. same_r path (d_eff=10 > 6 forces _compress_batch_box_split_same_r even in rank_cap_mode).
    phi_10 = rng.standard_normal((g_sz, k_prop, 10))
    for col, r_i in enumerate(rare_ids.tolist()):
        phi_10[:, :, col] = 0.0
        phi_10[:, r_i, col] = 1.0
    for rc_flag in (False, True):
        i_sr_n, w_sr_n = randomized_moment_compress_batch(
            p_b, phi_10, k_tgt, seed=11820, box_split=True, rank_cap_mode=rc_flag
        )
        i_sr_s, w_sr_s = randomized_moment_compress_batch(
            p_b,
            phi_10,
            k_tgt,
            seed=11820,
            box_split=True,
            rank_cap_mode=rc_flag,
            rare_mask=rare_b,
            prefix_k=16,
        )
        for g in range(g_sz):
            _assert_compression_invariants(p_b[g], phi_10[g], i_sr_s[g], w_sr_s[g], k_tgt)
            assert sorted(zip(i_sr_n[g].tolist(), w_sr_n[g].tolist())) == sorted(
                zip(i_sr_s[g].tolist(), w_sr_s[g].tolist())
            )
            assert bool(rare_b[g, i_sr_s[g, 0]])
            assert int(np.sum(rare_b[g, i_sr_s[g, :16]])) >= 1

    # d2. box_split=False (legacy _compress_batch_tree_fast and 1D _compress_core_1d).
    i_lf_n, w_lf_n = randomized_moment_compress_batch(
        p_b, phi_10, k_tgt, seed=11821, box_split=False
    )
    i_lf_s, w_lf_s = randomized_moment_compress_batch(
        p_b, phi_10, k_tgt, seed=11821, box_split=False, rare_mask=rare_b, prefix_k=16
    )
    for g in range(g_sz):
        _assert_compression_invariants(p_b[g], phi_10[g], i_lf_s[g], w_lf_s[g], k_tgt)
        assert sorted(zip(i_lf_n[g].tolist(), w_lf_n[g].tolist())) == sorted(
            zip(i_lf_s[g].tolist(), w_lf_s[g].tolist())
        )
        assert bool(rare_b[g, i_lf_s[g, 0]])

    i_1d_n, w_1d_n = randomized_moment_compress_1d(p_b[0], phi_10[0], k_tgt, 11822, box_split=False)
    i_1d_s, w_1d_s = randomized_moment_compress_1d(
        p_b[0], phi_10[0], k_tgt, 11822, box_split=False, rare_mask=rare_b[0], prefix_k=16
    )
    _assert_compression_invariants(p_b[0], phi_10[0], i_1d_s, w_1d_s, k_tgt)
    assert sorted(zip(i_1d_n.tolist(), w_1d_n.tolist())) == sorted(
        zip(i_1d_s.tolist(), w_1d_s.tolist())
    )
    assert bool(rare_b[0, i_1d_s[0]])

    # d3. valid_mask partial-support (4 roots with n_act=120 homogeneous sub-batch + 2 heterogeneous
    # 1D-fallback roots + 1 small-support root with n_act=12 + 1 all-masked root), with masked-out
    # indices deliberately marked rare_mask=True to verify invalid worlds are never promoted.
    vm = np.ones((g_sz, k_prop), dtype=bool)
    vm[0:4, 120:] = False  # homogeneous partial-support sub-batch (size >= 4)
    vm[4, 90:] = False  # heterogeneous partial-support -> 1D fallback
    vm[5, 75:] = False  # heterogeneous partial-support -> 1D fallback
    vm[6, 12:] = False  # small-support (n_act=12 < k_tgt=32) with zero padding
    vm[7, :] = False  # all-masked invalid root
    rare_vm = rare_b.copy()
    rare_vm[:, 150:] = True  # masked-out rare flags
    rare_vm[6, [1, 5]] = True
    p_vm = np.where(vm, p_b, 0.0)
    p_vm_norm = np.where(
        np.sum(p_vm, axis=1, keepdims=True) > 0.0,
        p_vm / np.maximum(np.sum(p_vm, axis=1, keepdims=True), 1.0e-300),
        0.0,
    )
    i_vm_n, w_vm_n = randomized_moment_compress_batch(
        p_b, phi_10[:, :, :4], k_tgt, seed=11823, valid_mask=vm, rank_cap_mode=True
    )
    i_vm_s, w_vm_s = randomized_moment_compress_batch(
        p_b,
        phi_10[:, :, :4],
        k_tgt,
        seed=11823,
        valid_mask=vm,
        rank_cap_mode=True,
        rare_mask=rare_vm,
        prefix_k=16,
    )
    assert bool(np.all(w_vm_s[7] == 0.0))
    for g in range(7):
        _assert_compression_invariants(p_vm_norm[g], phi_10[g, :, :4], i_vm_s[g], w_vm_s[g], k_tgt)
        assert sorted(zip(i_vm_n[g].tolist(), w_vm_n[g].tolist())) == sorted(
            zip(i_vm_s[g].tolist(), w_vm_s[g].tolist())
        )
        assert bool(np.all(vm[g, i_vm_s[g, w_vm_s[g] > 0.0]]))
        assert bool(rare_vm[g, i_vm_s[g, 0]])
        assert float(w_vm_s[g, 0]) > 1.0e-14
    # Under rank_cap_mode=False, small-support root 6 keeps all 20 zero-weight padded slots at 12..31.
    i_vm_nr, w_vm_nr = randomized_moment_compress_batch(
        p_b,
        phi_10[:, :, :4],
        k_tgt,
        seed=11823,
        valid_mask=vm,
        rank_cap_mode=False,
        rare_mask=rare_vm,
        prefix_k=16,
    )
    assert bool(np.all(w_vm_nr[6, :12] > 0.0))
    assert bool(np.all(w_vm_nr[6, 12:] == 0.0))
    assert bool(rare_vm[6, i_vm_nr[6, 0]])

    # d4. compress_worlds_two_stage_np with stage0_only=True (both k1==k0 and k1!=k0).
    worlds_s = rng.integers(0, 4, size=(g_sz, k_prop, 4, 37), dtype=np.uint8)
    wv_s = vm.astype(np.uint8)
    lw_s = np.log(np.maximum(p_b, 1.0e-300))
    res_s0_eq = compress_worlds_two_stage_np(
        worlds_s,
        wv_s,
        lw_s,
        phi_10[:, :, :4],
        k_stage0=32,
        k_stage1=32,
        seed=11824,
        rank_cap_mode=True,
        stage0_only=True,
        rare_mask=rare_vm,
        prefix_k=16,
    )
    assert np.array_equal(res_s0_eq.idx_stage0, res_s0_eq.idx_stage1)
    assert np.array_equal(res_s0_eq.w_stage0, res_s0_eq.w_stage1)
    assert np.array_equal(res_s0_eq.worlds_stage0, res_s0_eq.worlds_stage1)
    for g in range(7):
        assert bool(rare_vm[g, res_s0_eq.idx_stage0[g, 0]])
        assert np.array_equal(res_s0_eq.worlds_stage0[g], worlds_s[g, res_s0_eq.idx_stage0[g]])

    res_s0_ne = compress_worlds_two_stage_np(
        worlds_s,
        wv_s,
        lw_s,
        phi_10[:, :, :4],
        k_stage0=32,
        k_stage1=16,
        seed=11824,
        rank_cap_mode=True,
        stage0_only=True,
        rare_mask=rare_vm,
        prefix_k=16,
    )
    assert np.array_equal(res_s0_ne.idx_stage0, res_s0_eq.idx_stage0)
    assert np.array_equal(res_s0_ne.w_stage0, res_s0_eq.w_stage0)
    assert res_s0_ne.idx_stage1.shape == (g_sz, 16)
    assert bool(np.all(res_s0_ne.w_stage1 == 0.0))


def test_wave128a_get_cpp_rank_cube_batch_teardown_and_env_disable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Setting sys.modules['_mahcu_tpu_ext']=None or env disable must never poison lazy imports."""
    from types import SimpleNamespace

    import hydra3_v8.balanced_compress as bc

    baseline_fn = bc._get_cpp_rank_cube_batch()

    def _fake_fn(*_a: object, **_kw: object) -> dict[str, np.ndarray]:
        return {}

    fake_mod = SimpleNamespace(rank_cube_compress_batch=_fake_fn)
    real_import_module = bc.importlib.import_module
    import_calls = 0

    with monkeypatch.context() as mp_cold:

        def _fake_import_ok(name: str, package: str | None = None) -> object:
            nonlocal import_calls
            if name == "_mahcu_tpu_ext":
                import_calls += 1
                mp_cold.setitem(sys.modules, name, fake_mod)
                return fake_mod
            return real_import_module(name, package)

        mp_cold.delenv("HYDRA3_DISABLE_CPP_RANK_CUBE", raising=False)
        mp_cold.delitem(sys.modules, "_mahcu_tpu_ext", raising=False)
        mp_cold.setattr(bc, "_CPP_RC_TRIED_IMPORT", False)
        mp_cold.setattr(bc.importlib, "import_module", _fake_import_ok)

        path_before = list(sys.path)
        with monkeypatch.context() as mp_block:
            mp_block.setitem(sys.modules, "_mahcu_tpu_ext", None)
            assert bc._get_cpp_rank_cube_batch() is None
            assert bc._CPP_RC_TRIED_IMPORT is False
            assert import_calls == 0
            assert sys.path == path_before

        # Env disable skips import without poisoning cached state.
        with monkeypatch.context() as mp_env:
            mp_env.setenv("HYDRA3_DISABLE_CPP_RANK_CUBE", "1")
            assert bc._get_cpp_rank_cube_batch() is None
            assert bc._CPP_RC_TRIED_IMPORT is False
            assert import_calls == 0

        # Teardown deletes None & env override; lazy import recovers cleanly.
        assert bc._get_cpp_rank_cube_batch() is _fake_fn
        assert import_calls == 1
        assert bc._CPP_RC_TRIED_IMPORT is False

        # Second call hits sys.modules fast-path without re-importing.
        assert bc._get_cpp_rank_cube_batch() is _fake_fn
        assert import_calls == 1

        # Env disable overrides even an already-loaded module.
        with monkeypatch.context() as mp_env2:
            mp_env2.setenv("HYDRA3_DISABLE_CPP_RANK_CUBE", "1")
            assert bc._get_cpp_rank_cube_batch() is None
        assert bc._get_cpp_rank_cube_batch() is _fake_fn

    # Older module lacking rank_cube_compress_batch attribute falls back cleanly.
    with monkeypatch.context() as mp_old:
        mp_old.delenv("HYDRA3_DISABLE_CPP_RANK_CUBE", raising=False)
        mp_old.setitem(sys.modules, "_mahcu_tpu_ext", SimpleNamespace())
        assert bc._get_cpp_rank_cube_batch() is None

    # Genuine ImportError caches _CPP_RC_TRIED_IMPORT=True so repeat calls do not retry.
    fail_calls = 0

    def _fake_import_err(name: str, package: str | None = None) -> object:
        nonlocal fail_calls
        if name == "_mahcu_tpu_ext":
            fail_calls += 1
            raise ImportError("simulated missing _mahcu_tpu_ext")
        return real_import_module(name, package)

    with monkeypatch.context() as mp_err:
        mp_err.delenv("HYDRA3_DISABLE_CPP_RANK_CUBE", raising=False)
        mp_err.delitem(sys.modules, "_mahcu_tpu_ext", raising=False)
        mp_err.setattr(bc, "_CPP_RC_TRIED_IMPORT", False)
        mp_err.setattr(bc.importlib, "import_module", _fake_import_err)
        assert bc._get_cpp_rank_cube_batch() is None
        assert bc._CPP_RC_TRIED_IMPORT is True
        assert fail_calls == 1
        assert bc._get_cpp_rank_cube_batch() is None
        assert fail_calls == 1

    # Live teardown preserves original binding without re-running PyInit.
    with monkeypatch.context() as mp_live:
        mp_live.setitem(sys.modules, "_mahcu_tpu_ext", None)
        assert bc._get_cpp_rank_cube_batch() is None
    assert bc._get_cpp_rank_cube_batch() is baseline_fn


def test_wave128a_cpp_rank_cube_dispatch_contract_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact mocked C++ dispatch contract, RNG advancement, and Python fallback gates."""
    from types import SimpleNamespace

    calls: list[dict[str, object]] = []

    def _spy_rank_cube(
        p_in: np.ndarray,
        phi_in: np.ndarray,
        vm_in: np.ndarray | None,
        rm_in: np.ndarray | None,
        k_target: int,
        rank_cap_mode: bool,
        prefix_k: int,
        tol: float,
        seed: int,
        num_threads: int,
    ) -> dict[str, np.ndarray]:
        calls.append(
            {
                "p": p_in,
                "phi": phi_in,
                "vm": vm_in,
                "rm": rm_in,
                "k_target": k_target,
                "rank_cap_mode": rank_cap_mode,
                "prefix_k": prefix_k,
                "tol": tol,
                "seed": seed,
                "num_threads": num_threads,
            }
        )
        g_sz = int(p_in.shape[0])
        idx = np.broadcast_to(np.arange(k_target, dtype=np.int32), (g_sz, k_target)).copy()
        w = np.full((g_sz, k_target), 1.0 / float(k_target), dtype=np.float64)
        return {
            "indices": idx,
            "weights": w,
            "max_moment_err": np.zeros((g_sz,), dtype=np.float64),
            "effective_rank": np.ones((g_sz,), dtype=np.int32),
        }

    rng = np.random.default_rng(12801)
    g_sz, k_in, d_in, k_tgt = 6, 48, 8, 16
    # Non-contiguous slices test that C-contiguity is enforced before calling C++.
    p_nc = rng.uniform(0.1, 1.0, size=(g_sz, k_in * 2))[:, ::2]
    phi_nc = rng.standard_normal((g_sz, k_in * 2, d_in))[:, ::2, :]
    vm_nc = np.ones((g_sz, k_in * 2), dtype=bool)[:, ::2]
    rm_nc = np.zeros((g_sz, k_in * 2), dtype=bool)[:, ::2]
    rm_nc[:, 0] = True
    assert not p_nc.flags["C_CONTIGUOUS"]
    assert not phi_nc.flags["C_CONTIGUOUS"]

    monkeypatch.delenv("HYDRA3_DISABLE_CPP_RANK_CUBE", raising=False)
    monkeypatch.setitem(
        sys.modules, "_mahcu_tpu_ext", SimpleNamespace(rank_cube_compress_batch=_spy_rank_cube)
    )

    # 1. Exact dispatch contract + C-contiguity + RNG advancement across repeated calls.
    shared_rng = np.random.default_rng(12802)
    idx1, w1 = randomized_moment_compress_batch(
        p_nc,
        phi_nc,
        k_tgt,
        rng=shared_rng,
        valid_mask=vm_nc,
        rare_mask=rm_nc,
        box_split=True,
        rank_cap_mode=True,
        prefix_k=8,
        tol=2.0e-12,
    )
    idx2, w2 = randomized_moment_compress_batch(
        p_nc,
        phi_nc,
        k_tgt,
        rng=shared_rng,
        valid_mask=vm_nc,
        rare_mask=rm_nc,
        box_split=True,
        rank_cap_mode=False,
        prefix_k=12,
        tol=1.0e-12,
    )
    assert len(calls) == 2
    assert idx1.shape == (g_sz, k_tgt) and idx1.dtype == np.int32
    assert w1.shape == (g_sz, k_tgt) and w1.dtype == np.float64
    assert idx2.shape == (g_sz, k_tgt) and w2.shape == (g_sz, k_tgt)
    c0, c1 = calls[0], calls[1]
    assert np.asarray(c0["p"]).flags["C_CONTIGUOUS"]
    assert np.asarray(c0["phi"]).flags["C_CONTIGUOUS"]
    assert np.asarray(c0["vm"]).flags["C_CONTIGUOUS"]
    assert np.asarray(c0["rm"]).flags["C_CONTIGUOUS"]
    assert c0["k_target"] == k_tgt
    assert c0["rank_cap_mode"] is True and c1["rank_cap_mode"] is False
    assert c0["prefix_k"] == 8 and c1["prefix_k"] == 12
    assert c0["tol"] == 2.0e-12 and c1["tol"] == 1.0e-12
    assert c0["num_threads"] == 0 and c1["num_threads"] == 0
    assert isinstance(c0["seed"], int) and 0 <= c0["seed"] < (1 << 63)
    assert c0["seed"] != c1["seed"]

    # Determinism: same integer seed derives identical cpp_seed.
    calls.clear()
    randomized_moment_compress_batch(p_nc, phi_nc, k_tgt, seed=7777, rank_cap_mode=True)
    randomized_moment_compress_batch(p_nc, phi_nc, k_tgt, seed=7777, rank_cap_mode=True)
    assert len(calls) == 2
    assert calls[0]["seed"] == calls[1]["seed"]
    assert calls[0]["vm"] is None and calls[0]["rm"] is None

    # Non-finite active phi raises ValueError BEFORE invoking C++.
    calls.clear()
    phi_bad = phi_nc.copy()
    phi_bad[0, 3, 2] = np.nan
    with pytest.raises(ValueError, match="finite"):
        randomized_moment_compress_batch(p_nc, phi_bad, k_tgt, seed=1)
    assert not calls

    # Two-stage compression also dispatches both stages with independent seeds (and 1 on stage0_only).
    calls.clear()
    worlds = np.zeros((g_sz, k_in, 4, 37), dtype=np.uint8)
    wv = np.ones((g_sz, k_in), dtype=np.uint8)
    lw = rng.standard_normal((g_sz, k_in))
    compress_worlds_two_stage_np(
        worlds, wv, lw, phi_nc, k_stage0=k_tgt, k_stage1=k_tgt, seed=12803, rank_cap_mode=True
    )
    assert len(calls) == 2
    assert calls[0]["seed"] != calls[1]["seed"]

    calls.clear()
    compress_worlds_two_stage_np(
        worlds,
        wv,
        lw,
        phi_nc,
        k_stage0=k_tgt,
        k_stage1=k_tgt,
        seed=12803,
        rank_cap_mode=True,
        stage0_only=True,
    )
    assert len(calls) == 1

    # 2. Fallback gates: C++ spy MUST NOT be called on any ineligible call.
    calls.clear()
    p_u = np.full((2, k_in), 1.0 / k_in, dtype=np.float64)
    phi_s = rng.standard_normal((2, k_in, 4))

    # (a) HYDRA3_DISABLE_CPP_RANK_CUBE=1
    with monkeypatch.context() as mp_dis:
        mp_dis.setenv("HYDRA3_DISABLE_CPP_RANK_CUBE", "1")
        i_d, w_d = randomized_moment_compress_batch(p_u, phi_s, k_tgt, seed=10)
        _assert_compression_invariants(p_u[0], phi_s[0], i_d[0], w_d[0], k_tgt)
    assert not calls

    # (b) retain_top_m > 0
    i_r, w_r = randomized_moment_compress_batch(p_u, phi_s, k_tgt, seed=11, retain_top_m=2)
    _assert_compression_invariants(p_u[0], phi_s[0], i_r[0], w_r[0], k_tgt)
    assert not calls

    # (c) box_split=False
    i_b, w_b = randomized_moment_compress_batch(p_u, phi_s, k_tgt, seed=12, box_split=False)
    _assert_compression_invariants(p_u[0], phi_s[0], i_b[0], w_b[0], k_tgt)
    assert not calls

    # (d) D > 31
    phi_d32 = rng.standard_normal((2, 64, 32))
    p_64 = np.full((2, 64), 1.0 / 64.0, dtype=np.float64)
    i_32, w_32 = randomized_moment_compress_batch(p_64, phi_d32, 40, seed=13)
    _assert_compression_invariants(p_64[0], phi_d32[0], i_32[0], w_32[0], 40)
    assert not calls

    # (e) Rank overflow D >= k_target preserves all D moments via Python fallback.
    phi_ov = rng.standard_normal((2, 32, 10))
    p_32 = np.full((2, 32), 1.0 / 32.0, dtype=np.float64)
    i_ov, w_ov = randomized_moment_compress_batch(p_32, phi_ov, 8, seed=14)
    _assert_compression_invariants(p_32[0], phi_ov[0], i_ov[0], w_ov[0], 8)
    assert not calls

    # (f) K > 256
    p_260 = np.full((2, 260), 1.0 / 260.0, dtype=np.float64)
    phi_260 = rng.standard_normal((2, 260, 4))
    i_260, w_260 = randomized_moment_compress_batch(p_260, phi_260, 32, seed=15)
    _assert_compression_invariants(p_260[0], phi_260[0], i_260[0], w_260[0], 32)
    assert not calls

    # (g) k_target > 128
    p_140 = np.full((2, 140), 1.0 / 140.0, dtype=np.float64)
    phi_140 = rng.standard_normal((2, 140, 2))
    i_140, w_140 = randomized_moment_compress_batch(p_140, phi_140, 129, seed=16)
    _assert_compression_invariants(p_140[0], phi_140[0], i_140[0], w_140[0], 129)
    assert not calls


def test_wave128a_live_cpp_rank_cube_moments_lean113_lean169_and_mt_determinism(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live C++23 rank_cube_compress_batch: moments < 1e-11, Lean #113, Lean #169, 1T == MT."""
    import hydra3_v8.balanced_compress as bc

    monkeypatch.delenv("HYDRA3_DISABLE_CPP_RANK_CUBE", raising=False)
    cpp_fn = bc._get_cpp_rank_cube_batch()
    if cpp_fn is None:
        pytest.skip("_mahcu_tpu_ext.rank_cube_compress_batch not available in current Python ABI")

    rng = np.random.default_rng(12809)
    g_sz, k_in, d_in, k_tgt = 64, 192, 12, 32
    p = np.empty((g_sz, k_in), dtype=np.float64)
    phi = np.zeros((g_sz, k_in, d_in), dtype=np.float64)
    vm = np.ones((g_sz, k_in), dtype=bool)
    rare = np.zeros((g_sz, k_in), dtype=bool)
    rare_ids = np.array([3, 19, 67, 131], dtype=np.intp)
    for g in range(g_sz):
        rare[g, rare_ids] = True
        if g % 4 == 0:
            p[g] = 0.985 / float(k_in - rare_ids.size)
            p[g, rare_ids] = 0.015 / float(rare_ids.size)
        else:
            p[g] = _sharp_weights(rng, k_in, scale=2.1)
            p[g, rare_ids] = 0.003
            p[g] /= float(np.sum(p[g]))
        if g % 5 == 0:
            vm[g, 168:] = False
            p[g, 168:] = np.nan
        phi[g] = rng.standard_normal((k_in, d_in))
        for col, r_i in enumerate(rare_ids.tolist()):
            phi[g, :, col] = 0.0
            phi[g, r_i, col] = 1.0
        if g % 6 == 1:
            phi[g, :, 6:] = phi[g, :, :6] @ rng.standard_normal((6, d_in - 6)) + 1.5
        if g % 8 == 0:
            phi[g] = 2.0  # quiet rank-1 root

    # 1. Bit-for-bit 1T == 4T == auto MT determinism + bool vs uint8 mask parity.
    out_1t = cpp_fn(p, phi, vm, rare, k_tgt, True, 16, 1.0e-12, 0x128A0001, 1)
    out_4t = cpp_fn(p, phi, vm, rare, k_tgt, True, 16, 1.0e-12, 0x128A0001, 4)
    out_mt = cpp_fn(p, phi, vm, rare, k_tgt, True, 16, 1.0e-12, 0x128A0001, 0)
    out_u8 = cpp_fn(
        p,
        phi,
        vm.astype(np.uint8),
        rare.astype(np.uint8),
        k_tgt,
        True,
        16,
        1.0e-12,
        0x128A0001,
        0,
    )
    for key in ("indices", "weights", "max_moment_err", "effective_rank"):
        assert np.array_equal(out_1t[key], out_4t[key]), f"1T != 4T on {key}"
        assert np.array_equal(out_1t[key], out_mt[key]), f"1T != auto MT on {key}"
        assert np.array_equal(out_1t[key], out_u8[key]), f"bool != uint8 mask on {key}"

    # 2. Moment conservation < 1e-11, Lean #113 cap, and Lean #169 rare_mask prefix invariance.
    out_raw = cpp_fn(p, phi, vm, None, k_tgt, True, 16, 1.0e-12, 0x128A0001, 0)
    out_zero_rm = cpp_fn(p, phi, vm, np.zeros_like(rare), k_tgt, True, 16, 1.0e-12, 0x128A0001, 0)
    assert np.array_equal(out_raw["indices"], out_zero_rm["indices"])
    assert np.array_equal(out_raw["weights"], out_zero_rm["weights"])

    es_cpp, _ = compute_compression_ess_stats(out_mt["indices"], out_mt["weights"])
    for g in range(g_sz):
        p_g = np.where(vm[g] & np.isfinite(p[g]) & (p[g] > 0.0), p[g], 0.0)
        p_g /= float(np.sum(p_g))
        idx_g = out_mt["indices"][g]
        w_g = out_mt["weights"][g]
        r_g = int(out_mt["effective_rank"][g])
        k0_g = k_tgt - r_g + 1
        _assert_compression_invariants(p_g, phi[g], idx_g, w_g, k_tgt, tol_moment=1.0e-11)
        assert float(out_mt["max_moment_err"][g]) < 1.0e-11
        assert float(np.max(w_g)) <= 1.0 / float(k0_g) + 1.0e-12
        assert float(es_cpp[g]) >= float(k0_g) - 1.0e-9
        assert sorted(zip(idx_g.tolist(), w_g.tolist())) == sorted(
            zip(out_raw["indices"][g].tolist(), out_raw["weights"][g].tolist())
        )
        pos_m = w_g > 1.0e-14
        r_cnt = int(np.sum(rare[g, idx_g[pos_m]]))
        o_cnt = int(np.sum(~rare[g, idx_g[pos_m]]))
        if r_cnt > 0 and o_cnt > 0:
            assert bool(rare[g, idx_g[0]])
            assert int(np.sum(rare[g, idx_g[:16]] & (w_g[:16] > 1.0e-14))) >= 1

    # 3. End-to-end randomized_moment_compress_batch matches invariants on live C++ fast-path.
    idx_e2e, w_e2e = randomized_moment_compress_batch(
        p, phi, k_tgt, seed=12810, valid_mask=vm, rare_mask=rare, rank_cap_mode=True, prefix_k=16
    )
    for g in range(g_sz):
        p_g = np.where(vm[g] & np.isfinite(p[g]) & (p[g] > 0.0), p[g], 0.0)
        p_g /= float(np.sum(p_g))
        _assert_compression_invariants(p_g, phi[g], idx_e2e[g], w_e2e[g], k_tgt, tol_moment=1.0e-11)

    # 4. Empty edge cases (G == 0, K == 0, D == 0) and strict C++ input validation.
    out_g0 = cpp_fn(
        np.zeros((0, 16), dtype=np.float64),
        np.zeros((0, 16, 4), dtype=np.float64),
        None,
        None,
        8,
        True,
        4,
        1.0e-12,
        0,
        0,
    )
    assert out_g0["indices"].shape == (0, 8) and out_g0["weights"].shape == (0, 8)
    assert out_g0["max_moment_err"].shape == (0,) and out_g0["effective_rank"].shape == (0,)

    out_k0 = cpp_fn(
        np.zeros((3, 0), dtype=np.float64),
        np.zeros((3, 0, 4), dtype=np.float64),
        None,
        None,
        8,
        True,
        4,
        1.0e-12,
        0,
        0,
    )
    assert out_k0["indices"].shape == (3, 8) and bool(np.all(out_k0["indices"] == 0))
    assert out_k0["weights"].shape == (3, 8) and bool(np.all(out_k0["weights"] == 0.0))

    with pytest.raises(ValueError, match="K"):
        cpp_fn(
            np.ones((1, 257), dtype=np.float64),
            np.zeros((1, 257, 1), dtype=np.float64),
            None,
            None,
            8,
        )
    with pytest.raises(ValueError, match="D"):
        cpp_fn(
            np.ones((1, 16), dtype=np.float64),
            np.zeros((1, 16, 32), dtype=np.float64),
            None,
            None,
            8,
        )
    with pytest.raises(ValueError, match="k_target"):
        cpp_fn(
            np.ones((1, 16), dtype=np.float64),
            np.zeros((1, 16, 2), dtype=np.float64),
            None,
            None,
            0,
        )
    with pytest.raises(ValueError, match="uint8 or bool"):
        cpp_fn(
            np.ones((1, 16), dtype=np.float64),
            np.zeros((1, 16, 2), dtype=np.float64),
            np.ones((1, 16), dtype=np.int32),
            None,
            8,
        )

    # 5. Live 6-thread concurrent execution parity against single-threaded reference.
    import ctypes
    import threading
    from concurrent.futures import ThreadPoolExecutor

    n_workers = 6
    seeds_mt = [0x128E0100 + t for t in range(n_workers)]
    refs_1t = [cpp_fn(p, phi, vm, rare, k_tgt, True, 16, 1.0e-12, s, 1) for s in seeds_mt]
    barrier = threading.Barrier(n_workers)

    def _run_worker(tid: int) -> None:
        barrier.wait(timeout=10.0)
        for _ in range(3):
            res = cpp_fn(p, phi, vm, rare, k_tgt, True, 16, 1.0e-12, seeds_mt[tid], 0)
            for key in ("indices", "weights", "max_moment_err", "effective_rank"):
                assert np.array_equal(res[key], refs_1t[tid][key]), (
                    f"worker {tid} mismatch on {key}"
                )

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_run_worker, t) for t in range(n_workers)]
        for fut in futs:
            fut.result()

    # 6. DLPack lanes=2 vector uint8 mask must be rejected by both valid_mask and rare_mask.
    class _DLDevice(ctypes.Structure):
        _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]

    class _DLDataType(ctypes.Structure):
        _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]

    class _DLTensor(ctypes.Structure):
        _fields_ = [
            ("data", ctypes.c_void_p),
            ("device", _DLDevice),
            ("ndim", ctypes.c_int32),
            ("dtype", _DLDataType),
            ("shape", ctypes.POINTER(ctypes.c_int64)),
            ("strides", ctypes.POINTER(ctypes.c_int64)),
            ("byte_offset", ctypes.c_uint64),
        ]

    class _DLManagedTensor(ctypes.Structure):
        _fields_ = [
            ("dl_tensor", _DLTensor),
            ("manager_ctx", ctypes.c_void_p),
            ("deleter", ctypes.c_void_p),
        ]

    _pycap_new = ctypes.pythonapi.PyCapsule_New
    _pycap_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    _pycap_new.restype = ctypes.py_object

    class _Lanes2MaskDLPack:
        def __init__(self, rows: int, cols: int) -> None:
            self._buf = (ctypes.c_uint8 * (rows * cols * 2))()
            self._shape = (ctypes.c_int64 * 2)(rows, cols)
            self._strides = (ctypes.c_int64 * 2)(cols, 1)
            self._mt = _DLManagedTensor(
                _DLTensor(
                    ctypes.addressof(self._buf),
                    _DLDevice(1, 0),
                    2,
                    _DLDataType(1, 8, 2),
                    self._shape,
                    self._strides,
                    0,
                ),
                None,
                None,
            )

        def __dlpack_device__(self) -> tuple[int, int]:
            return (1, 0)

        def __dlpack__(self, stream: object = None) -> object:
            del stream
            return _pycap_new(ctypes.addressof(self._mt), b"dltensor", None)

    p_dl = np.full((2, 8), 1.0 / 8.0, dtype=np.float64)
    phi_dl = np.zeros((2, 8, 2), dtype=np.float64)
    with pytest.raises((ValueError, TypeError)):
        cpp_fn(p_dl, phi_dl, _Lanes2MaskDLPack(2, 8), None, 4)
    with pytest.raises((ValueError, TypeError)):
        cpp_fn(p_dl, phi_dl, None, _Lanes2MaskDLPack(2, 8), 4)


def test_wave128e_validate_phi_finite_warnings_and_concurrent_first_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wave-128E regressions: zero RuntimeWarnings on +/-inf or 1e307 phi + PEP 489 import lock."""
    import threading
    import warnings
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    import hydra3_v8.balanced_compress as bc

    # 1) +inf/-inf canceling phi raises ValueError with 0 warnings; finite 1e307 dispatches cleanly.
    spy_calls = 0

    def _spy_rc(
        p_in: np.ndarray,
        _phi_in: np.ndarray,
        _vm: np.ndarray | None,
        _rm: np.ndarray | None,
        k_target: int,
        *_rest: object,
    ) -> dict[str, np.ndarray]:
        nonlocal spy_calls
        spy_calls += 1
        g_n = int(p_in.shape[0])
        return {
            "indices": np.broadcast_to(np.arange(k_target, dtype=np.int32), (g_n, k_target)).copy(),
            "weights": np.full((g_n, k_target), 1.0 / float(k_target), dtype=np.float64),
            "max_moment_err": np.zeros((g_n,), dtype=np.float64),
            "effective_rank": np.ones((g_n,), dtype=np.int32),
        }

    p_ok = np.full((2, 16), 1.0 / 16.0, dtype=np.float64)
    with monkeypatch.context() as mp_spy:
        mp_spy.delenv("HYDRA3_DISABLE_CPP_RANK_CUBE", raising=False)
        mp_spy.setitem(
            sys.modules, "_mahcu_tpu_ext", SimpleNamespace(rank_cube_compress_batch=_spy_rc)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")

            phi_cancel = np.zeros((2, 16, 4), dtype=np.float64)
            phi_cancel[0, 0, 0] = np.inf
            phi_cancel[0, 1, 0] = -np.inf
            with pytest.raises(ValueError, match="finite"):
                randomized_moment_compress_batch(p_ok, phi_cancel, 8, seed=12851)
            assert spy_calls == 0

            phi_large = np.full((2, 16, 4), 1.0e307, dtype=np.float64)
            idx_lg, w_lg = randomized_moment_compress_batch(p_ok, phi_large, 8, seed=12852)
            assert spy_calls == 1
            assert idx_lg.shape == (2, 8) and w_lg.shape == (2, 8)

            # Masked-out +/-inf/nan with active 1e307 must also dispatch cleanly with 0 warnings.
            vm_part = np.ones((2, 16), dtype=bool)
            vm_part[:, 12:] = False
            phi_masked = np.full((2, 16, 4), 1.0e307, dtype=np.float64)
            phi_masked[:, 12, :] = np.inf
            phi_masked[:, 13, :] = -np.inf
            phi_masked[:, 14:, :] = np.nan
            idx_mk, w_mk = randomized_moment_compress_batch(
                p_ok, phi_masked, 8, seed=12853, valid_mask=vm_part
            )
            assert spy_calls == 2
            assert idx_mk.shape == (2, 8) and w_mk.shape == (2, 8)

    # 2) PEP 489 multi-phase concurrent first import: racing threads block on _CPP_RC_IMPORT_LOCK
    # instead of returning None on a half-initialized module already inserted in sys.modules.
    real_import_module = bc.importlib.import_module
    phase1_inserted = threading.Event()
    allow_phase2 = threading.Event()
    import_calls = 0

    def _fake_fn(*_a: object, **_kw: object) -> dict[str, np.ndarray]:
        return {}

    half_mod = SimpleNamespace()

    with monkeypatch.context() as mp_race:

        def _two_phase_import(name: str, package: str | None = None) -> object:
            nonlocal import_calls
            if name == "_mahcu_tpu_ext":
                import_calls += 1
                # Phase 1: module object placed in sys.modules before exec_module binds symbols.
                mp_race.setitem(sys.modules, name, half_mod)
                phase1_inserted.set()
                assert allow_phase2.wait(timeout=5.0)
                # Phase 2: exec_module finishes binding rank_cube_compress_batch.
                half_mod.rank_cube_compress_batch = _fake_fn
                return half_mod
            return real_import_module(name, package)

        mp_race.delenv("HYDRA3_DISABLE_CPP_RANK_CUBE", raising=False)
        mp_race.delitem(sys.modules, "_mahcu_tpu_ext", raising=False)
        mp_race.setattr(bc, "_CPP_RC_TRIED_IMPORT", False)
        mp_race.setattr(bc.importlib, "import_module", _two_phase_import)

        n_racers = 5
        racers_started = threading.Barrier(n_racers + 1)

        def _racer() -> object:
            assert phase1_inserted.wait(timeout=5.0)
            racers_started.wait(timeout=5.0)
            return bc._get_cpp_rank_cube_batch()

        with ThreadPoolExecutor(max_workers=n_racers + 1) as ex:
            first_fut = ex.submit(bc._get_cpp_rank_cube_batch)
            racer_futs = [ex.submit(_racer) for _ in range(n_racers)]
            assert phase1_inserted.wait(timeout=5.0)
            racers_started.wait(timeout=5.0)
            time.sleep(0.02)
            # No racer may finish early with None while exec_module is in progress.
            assert not any(f.done() for f in racer_futs)
            allow_phase2.set()
            results = [first_fut.result(timeout=5.0)] + [f.result(timeout=5.0) for f in racer_futs]

        assert import_calls == 1
        assert all(fn is _fake_fn for fn in results)
        assert bc._CPP_RC_TRIED_IMPORT is False


def _make_wave148f_mahjong_fixture(
    g_sz: int = 10,
    k_prop: int = 96,
    seed: int = 14801,
) -> dict[str, object]:
    """Build realistic bf16-u16 `tok_h`, `phys_u32`, `sl_faces`, `desc_hard`, `h_cands` fixture."""
    import hydra3_v8._runtime as rt

    rng = np.random.default_rng(seed)
    worlds = np.zeros((g_sz, k_prop, 4, 37), dtype=np.uint8)
    for g in range(g_sz):
        for k in range(k_prop):
            worlds[g, k, 0, 0] = np.uint8(k)
            worlds[g, k, 0, 1] = np.uint8(g)
            worlds[g, k, 3, (g + k) % 34] = np.uint8(1 + (k % 3))
    wv = np.ones((g_sz, k_prop), dtype=np.uint8)
    lw = rng.standard_normal((g_sz, k_prop)) * 1.4
    phys = np.zeros((g_sz, k_prop, 3, 4), dtype=np.uint32)
    tok = np.zeros((g_sz, 39, 128), dtype=np.uint16)

    sl_faces = np.full((g_sz, 4), -1, dtype=np.int32)
    hnd = np.zeros((g_sz,), dtype=bool)
    desc_hard = np.full((g_sz, 8, 16), -1, dtype=np.int32)
    h_cands: list[np.ndarray] = []

    for g in range(g_sz):
        sc = (
            22000.0 + 1300.0 * float(g % 5),
            29000.0 - 800.0 * float(g % 4),
            25000.0 + 600.0 * float(g % 3),
            24000.0 - 1100.0 * float(g % 5),
        )
        for s_i, sv in enumerate(sc):
            tok[g, 34 + s_i, 12] = _f32_to_bf16_u16(sv / 100000.0)
        if g % 4 != 0:
            tok[g, 35 + (g % 4) - 1, 4] = _f32_to_bf16_u16(1.0)
        tok[g, 38, 7] = _f32_to_bf16_u16(0.15 + 0.08 * float(g))
        tok[g, 38, 12] = _f32_to_bf16_u16(float(g % 5) / 8.0)
        tok[g, 38, 13] = _f32_to_bf16_u16(float((g + 1) % 4) / 4.0)

        fset = [
            g % 7,
            32 if g == 6 else (10 + (g % 7)),
            33 if g == 6 else (20 + (g % 7)),
            -1 if g == 5 else (33 if g != 6 else 28),
        ]
        sl_faces[g] = fset
        hnd[g] = g in (2, 5)  # g=2 unpadded mixed root, g=5 padded mixed root

        cand_slots: list[int] = []
        for c_i, face in enumerate(fset):
            if face >= 0:
                desc_hard[g, c_i, rt.DESC_COL_KIND] = (
                    rt.KIND_RIICHI_DISCARD if c_i == 1 else rt.KIND_DISCARD
                )
                desc_hard[g, c_i, rt.DESC_COL_PRIMARY_FACE] = face
                cand_slots.append(c_i)
        if hnd[g]:
            desc_hard[g, 4, rt.DESC_COL_KIND] = rt.KIND_PON
            desc_hard[g, 4, rt.DESC_COL_PRIMARY_FACE] = fset[0]
            cand_slots.append(4)
        h_cands.append(np.asarray(cand_slots, dtype=np.int32))

        if g == g_sz - 2:
            wv[g, :] = 0  # all-invalid wv root
        elif g == g_sz - 1:
            lw[g, :] = np.nan  # all-nonfinite lw root
        else:
            if g == 3:
                wv[g, k_prop - 14 :] = 0
                lw[g, k_prop - 14 :] = np.nan
            for k in range(k_prop):
                if g == 1 and k < 6:
                    # Explicit single, double, and triple Ron with turn-order atamahane.
                    for o_i in range(3):
                        if (
                            (k == 0 and o_i == 0)
                            or (k == 1 and o_i == 1)
                            or (k == 2 and o_i == 2)
                            or (k == 3 and o_i in (0, 2))
                            or (k == 4 and o_i in (1, 2))
                            or k == 5
                        ):
                            mask = (1 << fset[0]) | (1 << fset[1]) | (1 << fset[2])
                            phys[g, k, o_i, 1] = np.uint32(mask & 0xFFFFFFFF)
                            phys[g, k, o_i, 2] = np.uint32(((mask >> 32) & 3) << 2)
                            phys[g, k, o_i, 3] = np.uint32(((64 + 40 * (k + o_i)) & 0x3FF) << 14)
                    continue
                p_hit = 0.45 if (g % 2 == 0) else 0.04
                for o_i in range(3):
                    mask = 0
                    for f_v in fset:
                        if 0 <= f_v < 34 and float(rng.random()) < p_hit:
                            mask |= 1 << f_v
                    if mask != 0:
                        phys[g, k, o_i, 1] = np.uint32(mask & 0xFFFFFFFF)
                        phys[g, k, o_i, 2] = np.uint32(((mask >> 32) & 3) << 2)
                        bp10 = int(rng.integers(24, 320))
                        phys[g, k, o_i, 3] = np.uint32((bp10 & 0x3FF) << 14)

    root_uids = np.array([1000 + 17 * g for g in range(g_sz)], dtype=np.uint64)
    return {
        "worlds": worlds,
        "wv": wv,
        "lw": lw,
        "phys": phys,
        "tok": tok,
        "sl_faces": sl_faces,
        "hnd": hnd,
        "desc_hard": desc_hard,
        "h_cands": h_cands,
        "root_uids": root_uids,
    }


def test_wave148f_fused_rank_cube_runtime_wiring_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Wave-148F Stage-0/Stage-2 thin Python glue contract, telemetry, CV, and fallbacks."""
    from types import SimpleNamespace

    import hydra3_v8._runtime as rt
    import hydra3_v8.search_v8_tpu as sv8

    monkeypatch.delenv("HYDRA3_DISABLE_CPP_RANK_CUBE", raising=False)
    fx = _make_wave148f_mahjong_fixture(g_sz=8, k_prop=64, seed=14802)
    worlds = fx["worlds"]
    wv = fx["wv"]
    lw = fx["lw"]
    phys = fx["phys"]
    tok = fx["tok"]
    sl_faces = fx["sl_faces"]
    hnd = fx["hnd"]
    desc_hard = fx["desc_hard"]
    h_cands = fx["h_cands"]
    root_uids = fx["root_uids"]
    assert isinstance(worlds, np.ndarray)
    assert isinstance(wv, np.ndarray)
    assert isinstance(lw, np.ndarray)
    assert isinstance(phys, np.ndarray)
    assert isinstance(tok, np.ndarray)
    assert isinstance(sl_faces, np.ndarray)
    assert isinstance(hnd, np.ndarray)
    assert isinstance(desc_hard, np.ndarray)
    assert isinstance(h_cands, list)
    assert isinstance(root_uids, np.ndarray)

    s0_calls: list[dict[str, object]] = []
    s2_calls: list[dict[str, object]] = []

    class _MockFusedMext:
        def rank_cube_action_diff_stage0_batch(
            self,
            w_raw: np.ndarray,
            wv_raw: np.ndarray,
            lw_final: np.ndarray,
            phys_u32: np.ndarray,
            tok_h: np.ndarray,
            sl_f: np.ndarray,
            payoff: np.ndarray,
            k0: int,
            k1: int,
            seed: int,
            *,
            has_non_discard: np.ndarray | None = None,
            root_uids: np.ndarray | None = None,
            temp: float = 1.0,
            tol: float = 1.0e-12,
            prefix_k: int = 16,
            rank_cap_mode: bool = True,
            stage0_only: bool = True,
            return_idx: bool = False,
            num_threads: int = 0,
        ) -> dict[str, np.ndarray]:
            s0_calls.append(
                {
                    "w_raw": w_raw,
                    "wv_raw": wv_raw,
                    "lw_final": lw_final,
                    "phys_u32": phys_u32,
                    "tok_h": tok_h,
                    "sl_faces": sl_f,
                    "payoff": payoff,
                    "k0": k0,
                    "k1": k1,
                    "seed": seed,
                    "has_non_discard": has_non_discard,
                    "root_uids": root_uids,
                    "temp": temp,
                    "tol": tol,
                    "prefix_k": prefix_k,
                    "rank_cap_mode": rank_cap_mode,
                    "stage0_only": stage0_only,
                    "return_idx": return_idx,
                    "num_threads": num_threads,
                }
            )
            g_n, k_p = int(w_raw.shape[0]), int(w_raw.shape[1])
            m_s = int(sl_f.shape[1])
            p_n, hm, _ = rt._softmax_valid_p_norm_np(wv_raw, lw_final, temp)
            ctrl_a = compute_per_action_settlement_control_np(phys_u32, tok_h, sl_f, payoff=payoff)
            tot = k0 + k1
            idx_a = np.broadcast_to(np.arange(tot, dtype=np.int32) % k_p, (g_n, tot)).copy()
            wt_a = np.where(
                hm[:, None], np.full((g_n, tot), 1.0 / float(tot), dtype=np.float64), 0.0
            )
            g_ar = np.arange(g_n, dtype=np.intp)[:, None]
            w_o = np.ascontiguousarray(w_raw[g_ar, idx_a], dtype=np.uint8)
            wv_o = np.ascontiguousarray((wv_raw[g_ar, idx_a] > 0) & (wt_a > 0.0), dtype=np.uint8)
            w_o[~hm] = 0
            wv_o[~hm] = 0
            es0, eh0 = compute_compression_ess_stats(idx_a[:, :k0], 2.0 * wt_a[:, :k0])
            ess_f = np.where(hm, 0.5, 0.0).astype(np.float64)
            out: dict[str, np.ndarray] = {
                "worlds": w_o,
                "wv": wv_o,
                "weights": np.ascontiguousarray(wt_a, dtype=np.float64),
                "p_norm": np.ascontiguousarray(p_n, dtype=np.float64),
                "ctrl_all": np.ascontiguousarray(ctrl_a, dtype=np.float64).reshape(g_n, k_p, m_s),
                "ess_frac": ess_f,
                "ess_slot0": es0,
                "ess_hid0": eh0,
            }
            if return_idx:
                out["idx"] = idx_a
            return out

        def rank_cube_recompress_stage2_batch(
            self,
            w_raw: np.ndarray,
            wv_raw: np.ndarray,
            p_norm: np.ndarray,
            ctrl_all: np.ndarray,
            global_roots: np.ndarray,
            local_roots: np.ndarray,
            surv_cols: np.ndarray,
            worlds_inout: np.ndarray,
            wv_inout: np.ndarray,
            weights_inout: np.ndarray,
            k0: int,
            k1: int,
            *,
            root_seeds: np.ndarray | None = None,
            seed: int = 0,
            valid_mask: np.ndarray | None = None,
            tol: float = 1.0e-12,
            return_idx1: bool = False,
            num_threads: int = 0,
        ) -> dict[str, np.ndarray]:
            s2_calls.append(
                {
                    "w_raw": w_raw,
                    "wv_raw": wv_raw,
                    "p_norm": p_norm,
                    "ctrl_all": ctrl_all,
                    "global_roots": global_roots.copy(),
                    "local_roots": local_roots.copy(),
                    "surv_cols": surv_cols.copy(),
                    "k0": k0,
                    "k1": k1,
                    "root_seeds": None if root_seeds is None else root_seeds.copy(),
                    "seed": seed,
                    "valid_mask": valid_mask,
                    "tol": tol,
                    "return_idx1": return_idx1,
                    "num_threads": num_threads,
                }
            )
            n_sel = int(global_roots.shape[0])
            k_p = int(w_raw.shape[1])
            idx1 = np.empty((n_sel, k1), dtype=np.int32)
            es1 = np.zeros((n_sel,), dtype=np.float64)
            eh1 = np.zeros((n_sel,), dtype=np.float64)
            for i in range(n_sel):
                gi = int(global_roots[i])
                li = int(local_roots[i])
                has_p = bool(np.sum(p_norm[li]) > 0.0)
                if not has_p:
                    worlds_inout[gi, k0 : k0 + k1] = 0
                    wv_inout[gi, k0 : k0 + k1] = 0
                    weights_inout[gi, k0 : k0 + k1] = 0.0
                    idx1[i] = 0
                else:
                    row_i = (np.arange(k1, dtype=np.int32) + li) % k_p
                    idx1[i] = row_i
                    worlds_inout[gi, k0 : k0 + k1] = w_raw[li, row_i]
                    weights_inout[gi, k0 : k0 + k1] = 0.5 / float(k1)
                    wv_inout[gi, k0 : k0 + k1] = (wv_raw[li, row_i] > 0).astype(np.uint8)
                    es1[i] = float(k1)
                    eh1[i] = float(k1)
            res: dict[str, np.ndarray] = {"ess_slot1": es1, "ess_hid1": eh1}
            if return_idx1:
                res["idx1"] = idx1
            return res

        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: object, sb_list: list[bytes], *_a: object, **kw: object
        ) -> dict[str, object]:
            gn = len(sb_list)
            kk = int(kw["K"])  # type: ignore[arg-type]
            return {
                "worlds_4x37": worlds[:gn, :kk].copy(),
                "world_valid": wv[:gn, :kk].copy(),
                "log_lik_delta": lw[:gn, :kk].copy(),
            }

        def compute_world_physics_batch(
            self, _sp: object, sb_list: list[bytes], w_in: np.ndarray, *_a: object
        ) -> np.ndarray:
            return phys[: len(sb_list), : int(w_in.shape[1])].copy()

    mock_mext = _MockFusedMext()
    assert rt._mext_has_fused_rank_cube(mock_mext)
    assert rt._mext_has_fused_rank_cube_stage2(mock_mext)
    assert not rt._mext_has_fused_rank_cube(None)
    assert not rt._mext_has_fused_rank_cube(SimpleNamespace())

    # 1. Stage-0 fused call with residual_cv=True, stage0_only=True, root_uids, has_non_discard.
    s2_ctx: dict[str, object] = {}
    cv_ctx: dict[str, object] = {}
    tel = sv8.V8SearchTelemetry()
    seed_u64 = 0x148F001122334455
    pay_custom = np.array([1.2, 0.5, -0.1, -1.6], dtype=np.float32)
    w_o, wv_o, wt_o, ess_o = rt.cube_compress_two_stage_packed_np(
        worlds,
        wv,
        lw,
        phys,
        tok,
        k_w=32,
        seed_u64=seed_u64,
        temp=0.9,
        shortlist_tile_faces=sl_faces,
        shortlist_has_non_discard=hnd,
        rank_cap_mode=True,
        use_action_diff_features=True,
        payoff=pay_custom,
        telemetry=tel,
        stage2_ctx_out=s2_ctx,
        residual_cv_ctx_out=cv_ctx,
        stage0_only=True,
        root_uids=root_uids,
        mext=mock_mext,
    )
    assert len(s0_calls) == 1
    c0 = s0_calls[0]
    assert c0["seed"] == ((seed_u64 ^ 0x43554245) & ((1 << 64) - 1))
    assert c0["k0"] == 16 and c0["k1"] == 16
    assert c0["return_idx"] is True and c0["stage0_only"] is True
    assert c0["rank_cap_mode"] is True and c0["temp"] == 0.9
    assert np.asarray(c0["has_non_discard"]).dtype == np.uint8
    assert np.array_equal(np.asarray(c0["has_non_discard"]), hnd.astype(np.uint8))
    assert np.array_equal(np.asarray(c0["root_uids"]), root_uids)
    assert ess_o.dtype == np.float32 and ess_o.shape == (8,)
    assert w_o.shape == (8, 32, 4, 37) and wv_o.shape == (8, 32) and wt_o.shape == (8, 32)
    assert tel.cube_ess_roots == 6  # 2 invalid roots excluded
    assert s2_ctx["mext"] is mock_mext
    assert s2_ctx["stage1_deferred"] is True and "phi_stage1" not in s2_ctx
    assert "ctrl_bank_mean" in cv_ctx and "ctrl_sel" in cv_ctx

    # 2. Deferred Stage-1 materialization works lazily on Stage-0 fast-path s2_ctx (incl. mixed root 2).
    w_def, wv_def, wt_def = w_o.copy(), wv_o.copy(), wt_o.copy()
    es_d, eh_d = rt.complete_deferred_rank_cube_stage1_np(
        s2_ctx, w_def, wv_def, wt_def, global_roots=[2, 5], local_roots=[2, 5]
    )
    assert es_d.shape == (2,) and eh_d.shape == (2,)
    assert bool(np.all(es_d > 0.0))
    ctrl_all_ref = np.asarray(s2_ctx["ctrl_all"], dtype=np.float64)
    p_norm_ref = np.asarray(s2_ctx["p_norm"], dtype=np.float64)
    w_s1_r2 = 2.0 * wt_def[2, 16:32]
    idx_s1_r2 = w_def[2, 16:32, 0, 0].astype(np.intp)
    assert (
        abs(
            float(w_s1_r2 @ (-ctrl_all_ref[2, idx_s1_r2, 0]))
            - float(p_norm_ref[2] @ (-ctrl_all_ref[2, :, 0]))
        )
        < 1.0e-11
    )

    # 3. Stage-2 fused recompression picks up mext from s2_ctx, supports (surv, h_cands, desc_hard) & CV.
    aligned = rt.align_residual_cv_to_candidates_np(cv_ctx, desc_hard, h_cands)
    assert aligned is not None
    _, cv_sel_list = aligned
    ctrl_sel = np.asarray(cv_ctx["ctrl_sel"], dtype=np.float64).copy()
    surv = [np.array([0, 1], dtype=np.int32) for _ in range(8)]
    es1, eh1 = rt.recompress_rank_cube_stage2_survivors_np(
        s2_ctx,
        w_o,
        wv_o,
        wt_o,
        global_roots=[0, 2, 6],
        local_roots=[0, 2, 6],
        surv=surv,
        h_cands=h_cands,
        desc_hard=desc_hard,
        ctrl_sel=ctrl_sel,
        cv_sel_list=cv_sel_list,
    )
    assert len(s2_calls) == 1
    c2 = s2_calls[0]
    assert c2["return_idx1"] is True
    assert np.array_equal(np.asarray(c2["global_roots"]), np.array([0, 2, 6], dtype=np.int32))
    assert np.array_equal(np.asarray(c2["surv_cols"]), np.array([[0, 1], [0, 1], [0, 1]]))
    assert c2["root_seeds"] is not None
    # Root 6 == g_sz - 2 is the all-invalid wv==0 root -> 0.0 ESS and zeroed Stage-1 CV slices.
    assert es1.tolist() == [16.0, 16.0, 0.0] and eh1.tolist() == [16.0, 16.0, 0.0]
    assert bool(np.all(ctrl_sel[6, 16:32] == 0.0))
    assert bool(np.all(cv_sel_list[6][:, 16:32] == 0.0))
    # Calling Stage-2 without ctrl_sel / cv_sel_list passes return_idx1=False.
    rt.recompress_rank_cube_stage2_survivors_np(
        s2_ctx,
        w_o,
        wv_o,
        wt_o,
        global_roots=[1],
        local_roots=[1],
        survivor_cols=np.array([[1, 2]], dtype=np.int32),
    )
    assert len(s2_calls) == 2 and s2_calls[1]["return_idx1"] is False

    # 4. sample_hard_worlds threads mext -> cube_compress on BOTH InfoNCE and non-InfoNCE branches.
    s0_calls.clear()
    cfg_noic = sv8.V8SearchConfig(
        cand_ckpt="a.st", opp_ckpt="b.st", k_worlds=32, k_prop=64, resampler="rank_cube"
    )
    rt.sample_hard_worlds(
        cfg=cfg_noic,
        mext=mock_mext,
        sp=SimpleNamespace(num_slots=2),
        telemetry=sv8.V8SearchTelemetry(),
        b2_logit_bias=0.0,
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=[f"R{i}".encode() for i in range(4)],
        tok_h=tok[:4],
        b1_h=None,
        b2_h=None,
        enc_h=None,
        seed_u64=14803,
        shortlist_tile_faces=sl_faces[:4],
    )
    assert len(s0_calls) == 1 and s0_calls[0]["return_idx"] is False
    cfg_ic = sv8.V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=32,
        k_prop=64,
        resampler="rank_cube",
        infonce_ckpt="ic.st",
    )
    rt.sample_hard_worlds(
        cfg=cfg_ic,
        mext=mock_mext,
        sp=SimpleNamespace(num_slots=2),
        telemetry=sv8.V8SearchTelemetry(),
        b2_logit_bias=0.0,
        infonce_score_fn=lambda _p, _e, w_in, *_a: np.zeros(w_in.shape[:2], dtype=np.float32),
        infonce_params="P",
        infonce_use_physics=False,
        sharding=None,
        sb_list=[f"R{i}".encode() for i in range(4)],
        tok_h=tok[:4],
        b1_h=None,
        b2_h=None,
        enc_h=np.zeros((4, 39, 8), dtype=np.float32),
        seed_u64=14804,
        shortlist_tile_faces=sl_faces[:4],
    )
    assert len(s0_calls) == 2

    # 5. Fallback gates: mock MUST NOT be called on ineligible inputs or when disabled.
    s0_calls.clear()
    s2_calls.clear()
    # (a) mext=None
    rt.cube_compress_two_stage_packed_np(
        worlds[:2],
        wv[:2],
        lw[:2],
        phys[:2],
        tok[:2],
        32,
        14805,
        shortlist_tile_faces=sl_faces[:2],
        rank_cap_mode=True,
        use_action_diff_features=True,
    )
    # (b) HYDRA3_DISABLE_CPP_RANK_CUBE=1
    with monkeypatch.context() as mp_dis:
        mp_dis.setenv("HYDRA3_DISABLE_CPP_RANK_CUBE", "1")
        rt.cube_compress_two_stage_packed_np(
            worlds[:2],
            wv[:2],
            lw[:2],
            phys[:2],
            tok[:2],
            32,
            14806,
            shortlist_tile_faces=sl_faces[:2],
            rank_cap_mode=True,
            use_action_diff_features=True,
            mext=mock_mext,
        )
        rt.recompress_rank_cube_stage2_survivors_np(
            s2_ctx,
            w_o,
            wv_o,
            wt_o,
            global_roots=[0],
            local_roots=[0],
            survivor_cols=np.array([[0, 1]], dtype=np.int32),
        )
    # (c) use_action_diff_features=False (box_split_cube)
    rt.cube_compress_two_stage_packed_np(
        worlds[:2],
        wv[:2],
        lw[:2],
        phys[:2],
        tok[:2],
        32,
        14807,
        shortlist_tile_faces=sl_faces[:2],
        rank_cap_mode=False,
        use_action_diff_features=False,
        mext=mock_mext,
    )
    # (d) float32 tok_h (not uint16 bf16 bits)
    rt.cube_compress_two_stage_packed_np(
        worlds[:2],
        wv[:2],
        lw[:2],
        phys[:2],
        np.zeros((2, 39, 128), dtype=np.float32),
        32,
        14808,
        shortlist_tile_faces=sl_faces[:2],
        rank_cap_mode=True,
        use_action_diff_features=True,
        mext=mock_mext,
    )
    # (e) Stage-2 non-contiguous weights array must fall back without mutating a temporary copy.
    wt_nc = np.asfortranarray(wt_o)
    rt.recompress_rank_cube_stage2_survivors_np(
        s2_ctx,
        w_o,
        wv_o,
        wt_nc,
        global_roots=[0],
        local_roots=[0],
        survivor_cols=np.array([[0, 1]], dtype=np.int32),
    )
    assert not s0_calls
    assert not s2_calls


def test_wave148f_cpp_fused_rank_cube_stage0_and_stage2_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live C++23 Wave-148F fused Stage-0 & Stage-2 Rank-Cube vs Python parity (`<= 1e-11`)."""
    import importlib

    import hydra3_v8._runtime as rt
    import hydra3_v8.search_v8_tpu as sv8

    monkeypatch.delenv("HYDRA3_DISABLE_CPP_RANK_CUBE", raising=False)
    repo_root = Path(__file__).resolve().parents[2]
    for cand in (
        repo_root / "hydra3_tpu",
        repo_root / "build" / "hydra3-tpu",
        repo_root / "hydra3_tpu" / "cpp" / "build",
    ):
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.append(str(cand))
    try:
        mext = importlib.import_module("_mahcu_tpu_ext")
    except ImportError:
        mext = None
    if mext is None or not hasattr(mext, "rank_cube_action_diff_stage0_batch"):
        pytest.skip("_mahcu_tpu_ext.rank_cube_action_diff_stage0_batch not available")
    assert hasattr(mext, "rank_cube_recompress_stage2_batch")

    g_sz, k_prop, k_w = 10, 96, 64
    k0, k1 = 32, 32
    fx = _make_wave148f_mahjong_fixture(g_sz=g_sz, k_prop=k_prop, seed=14811)
    worlds = fx["worlds"]
    wv = fx["wv"]
    lw = fx["lw"]
    phys = fx["phys"]
    tok = fx["tok"]
    sl_faces = fx["sl_faces"]
    hnd = fx["hnd"]
    desc_hard = fx["desc_hard"]
    h_cands = fx["h_cands"]
    root_uids = fx["root_uids"]
    assert isinstance(worlds, np.ndarray)
    assert isinstance(wv, np.ndarray)
    assert isinstance(lw, np.ndarray)
    assert isinstance(phys, np.ndarray)
    assert isinstance(tok, np.ndarray)
    assert isinstance(sl_faces, np.ndarray)
    assert isinstance(hnd, np.ndarray)
    assert isinstance(desc_hard, np.ndarray)
    assert isinstance(h_cands, list)
    assert isinstance(root_uids, np.ndarray)

    pay_custom = np.array([1.25, 0.55, -0.05, -1.75], dtype=np.float64)
    seed_u64 = 0x148F2026CAFEBABE
    temp_val = 0.85

    # 1. Exact parity across stage0_only in {True, False} x use_residual_cv in {True, False}
    #    with root_uids and has_non_discard enabled (0-ULP shared Xoshiro256PP RNG stream).
    for stage0_only in (True, False):
        for use_cv in (False, True):
            s2_cpp: dict[str, object] = {}
            s2_py: dict[str, object] = {}
            cv_cpp: dict[str, object] | None = {} if use_cv else None
            cv_py: dict[str, object] | None = {} if use_cv else None
            tel_cpp = sv8.V8SearchTelemetry()
            tel_py = sv8.V8SearchTelemetry()

            w_c, wv_c, wt_c, ef_c = rt.cube_compress_two_stage_packed_np(
                worlds,
                wv,
                lw,
                phys,
                tok,
                k_w,
                seed_u64,
                temp=temp_val,
                shortlist_tile_faces=sl_faces,
                shortlist_has_non_discard=hnd,
                rank_cap_mode=True,
                use_action_diff_features=True,
                payoff=pay_custom,
                telemetry=tel_cpp,
                stage2_ctx_out=s2_cpp,
                residual_cv_ctx_out=cv_cpp,
                stage0_only=stage0_only,
                root_uids=root_uids,
                mext=mext,
            )
            w_p, wv_p, wt_p, ef_p = rt.cube_compress_two_stage_packed_np(
                worlds,
                wv,
                lw,
                phys,
                tok,
                k_w,
                seed_u64,
                temp=temp_val,
                shortlist_tile_faces=sl_faces,
                shortlist_has_non_discard=hnd,
                rank_cap_mode=True,
                use_action_diff_features=True,
                payoff=pay_custom,
                telemetry=tel_py,
                stage2_ctx_out=s2_py,
                residual_cv_ctx_out=cv_py,
                stage0_only=stage0_only,
                root_uids=root_uids,
                mext=None,
            )

            assert np.array_equal(w_c, w_p)
            assert np.array_equal(wv_c, wv_p)
            assert float(np.max(np.abs(wt_c - wt_p))) <= 1.0e-11
            assert ef_c.dtype == np.float32 and ef_p.dtype == np.float32
            assert float(np.max(np.abs(ef_c - ef_p))) <= 1.0e-6

            pn_c = np.asarray(s2_cpp["p_norm"], dtype=np.float64)
            pn_p = np.asarray(s2_py["p_norm"], dtype=np.float64)
            ca_c = np.asarray(s2_cpp["ctrl_all"], dtype=np.float64)
            ca_p = np.asarray(s2_py["ctrl_all"], dtype=np.float64)
            assert float(np.max(np.abs(pn_c - pn_p))) <= 1.0e-11
            assert float(np.max(np.abs(ca_c - ca_p))) <= 1.0e-11
            assert tel_cpp.cube_ess_roots == tel_py.cube_ess_roots
            assert abs(tel_cpp.cube_ess_slot_sum - tel_py.cube_ess_slot_sum) <= 1.0e-11
            assert abs(tel_cpp.cube_ess_hidden_sum - tel_py.cube_ess_hidden_sum) <= 1.0e-11

            # Verify direct C++ ess_frac (f64), ess_slot0, ess_hid0 <= 1e-11 vs reference.
            seed_cube = (seed_u64 ^ 0x43554245) & ((1 << 64) - 1)
            raw_c = mext.rank_cube_action_diff_stage0_batch(
                worlds,
                wv,
                lw,
                phys,
                tok,
                sl_faces,
                pay_custom,
                k0,
                k1,
                seed_cube,
                has_non_discard=hnd.astype(np.uint8),
                root_uids=root_uids,
                temp=temp_val,
                rank_cap_mode=True,
                stage0_only=stage0_only,
                return_idx=True,
            )
            valid_m = (wv > 0) & np.isfinite(lw)
            n_v = np.sum(valid_m, axis=1)
            ef_ref_f64 = np.where(
                n_v > 0,
                (1.0 / np.maximum(np.sum(pn_p * pn_p, axis=1), 1.0e-300)) / np.maximum(n_v, 1),
                0.0,
            )
            assert float(np.max(np.abs(raw_c["ess_frac"] - ef_ref_f64))) <= 1.0e-11
            es0_ref, eh0_ref = compute_compression_ess_stats(
                raw_c["idx"][:, :k0], 2.0 * wt_p[:, :k0]
            )
            assert float(np.max(np.abs(raw_c["ess_slot0"] - es0_ref))) <= 1.0e-11
            assert float(np.max(np.abs(raw_c["ess_hid0"] - eh0_ref))) <= 1.0e-11

            if use_cv:
                assert cv_cpp is not None and cv_py is not None
                assert (
                    float(
                        np.max(
                            np.abs(
                                np.asarray(cv_cpp["ctrl_bank_mean"])
                                - np.asarray(cv_py["ctrl_bank_mean"])
                            )
                        )
                    )
                    <= 1.0e-11
                )
                assert (
                    float(
                        np.max(
                            np.abs(np.asarray(cv_cpp["ctrl_sel"]) - np.asarray(cv_py["ctrl_sel"]))
                        )
                    )
                    <= 1.0e-11
                )

            # Stage-2 survivor recompression parity (both survivor_cols & surv/h_cands/desc_hard).
            sel_roots = [0, 1, 2, 5, 6, 8]
            surv_cols = np.array([[0, 1], [1, 2], [0, 2], [0, 3], [1, 2], [0, 1]], dtype=np.int32)
            csel_c = (
                np.asarray(cv_cpp["ctrl_sel"], dtype=np.float64).copy()
                if use_cv and cv_cpp
                else None
            )
            csel_p = (
                np.asarray(cv_py["ctrl_sel"], dtype=np.float64).copy() if use_cv and cv_py else None
            )
            aligned_c = (
                rt.align_residual_cv_to_candidates_np(cv_cpp, desc_hard, h_cands)
                if use_cv
                else None
            )
            aligned_p = (
                rt.align_residual_cv_to_candidates_np(cv_py, desc_hard, h_cands) if use_cv else None
            )
            cvl_c = None if aligned_c is None else [a.copy() for a in aligned_c[1]]
            cvl_p = None if aligned_p is None else [a.copy() for a in aligned_p[1]]

            w_c2, wv_c2, wt_c2 = w_c.copy(), wv_c.copy(), wt_c.copy()
            w_p2, wv_p2, wt_p2 = w_p.copy(), wv_p.copy(), wt_p.copy()
            es1_c, eh1_c = rt.recompress_rank_cube_stage2_survivors_np(
                s2_cpp,
                w_c2,
                wv_c2,
                wt_c2,
                global_roots=sel_roots,
                local_roots=sel_roots,
                survivor_cols=surv_cols,
                ctrl_sel=csel_c,
                cv_sel_list=cvl_c,
                h_cands=h_cands if use_cv else None,
                desc_hard=desc_hard if use_cv else None,
            )
            es1_p, eh1_p = rt.recompress_rank_cube_stage2_survivors_np(
                s2_py,
                w_p2,
                wv_p2,
                wt_p2,
                global_roots=sel_roots,
                local_roots=sel_roots,
                survivor_cols=surv_cols,
                ctrl_sel=csel_p,
                cv_sel_list=cvl_p,
                h_cands=h_cands if use_cv else None,
                desc_hard=desc_hard if use_cv else None,
            )
            assert np.array_equal(w_c2, w_p2)
            assert np.array_equal(wv_c2, wv_p2)
            assert float(np.max(np.abs(wt_c2 - wt_p2))) <= 1.0e-11
            assert float(np.max(np.abs(es1_c - es1_p))) <= 1.0e-11
            assert float(np.max(np.abs(eh1_c - eh1_p))) <= 1.0e-11
            # Stage-0 prefix [0:k0] and unselected roots untouched.
            assert np.array_equal(w_c2[:, :k0], w_c[:, :k0])
            assert np.array_equal(wt_c2[:, :k0], wt_c[:, :k0])
            if use_cv:
                assert csel_c is not None and csel_p is not None
                assert float(np.max(np.abs(csel_c - csel_p))) <= 1.0e-11
                assert cvl_c is not None and cvl_p is not None
                for g_i in sel_roots:
                    assert float(np.max(np.abs(cvl_c[g_i] - cvl_p[g_i]))) <= 1.0e-11

            # Also verify Stage-2 via (surv, h_cands, desc_hard) including non-discard Pon survivor!
            surv_mix = [np.array([0, min(1, int(hc.size) - 1)], dtype=np.int32) for hc in h_cands]
            surv_mix[2] = np.array([0, int(h_cands[2].size) - 1], dtype=np.int32)  # DISCARD vs PON
            w_cm, wv_cm, wt_cm = w_c.copy(), wv_c.copy(), wt_c.copy()
            w_pm, wv_pm, wt_pm = w_p.copy(), wv_p.copy(), wt_p.copy()
            esm_c, ehm_c = rt.recompress_rank_cube_stage2_survivors_np(
                s2_cpp,
                w_cm,
                wv_cm,
                wt_cm,
                global_roots=[1, 2, 5],
                local_roots=[1, 2, 5],
                surv=surv_mix,
                h_cands=h_cands,
                desc_hard=desc_hard,
            )
            esm_p, ehm_p = rt.recompress_rank_cube_stage2_survivors_np(
                s2_py,
                w_pm,
                wv_pm,
                wt_pm,
                global_roots=[1, 2, 5],
                local_roots=[1, 2, 5],
                surv=surv_mix,
                h_cands=h_cands,
                desc_hard=desc_hard,
            )
            assert np.array_equal(w_cm, w_pm) and np.array_equal(wv_cm, wv_pm)
            assert float(np.max(np.abs(wt_cm - wt_pm))) <= 1.0e-11
            assert float(np.max(np.abs(esm_c - esm_p))) <= 1.0e-11
            assert float(np.max(np.abs(ehm_c - ehm_p))) <= 1.0e-11

            # Deferred Stage-1 materialization parity on remaining roots when stage0_only=True.
            if stage0_only:
                rem = [3, 4, 7, 9]
                esd_c, ehd_c = rt.complete_deferred_rank_cube_stage1_np(
                    s2_cpp, w_c2, wv_c2, wt_c2, global_roots=rem, local_roots=rem
                )
                esd_p, ehd_p = rt.complete_deferred_rank_cube_stage1_np(
                    s2_py, w_p2, wv_p2, wt_p2, global_roots=rem, local_roots=rem
                )
                assert np.array_equal(w_c2, w_p2) and np.array_equal(wv_c2, wv_p2)
                assert float(np.max(np.abs(wt_c2 - wt_p2))) <= 1.0e-11
                assert float(np.max(np.abs(esd_c - esd_p))) <= 1.0e-11
                assert float(np.max(np.abs(ehd_c - ehd_p))) <= 1.0e-11

    # 2. root_uids=None parity + pure-Python (HYDRA3_DISABLE_CPP_RANK_CUBE=1) reference cross-check.
    s2_nru_c: dict[str, object] = {}
    s2_nru_p: dict[str, object] = {}
    w_nc, wv_nc, wt_nc, ef_nc = rt.cube_compress_two_stage_packed_np(
        worlds,
        wv,
        lw,
        phys,
        tok,
        k_w,
        seed_u64,
        temp=temp_val,
        shortlist_tile_faces=sl_faces,
        shortlist_has_non_discard=hnd,
        rank_cap_mode=True,
        use_action_diff_features=True,
        payoff=pay_custom,
        stage2_ctx_out=s2_nru_c,
        stage0_only=False,
        root_uids=None,
        mext=mext,
    )
    with monkeypatch.context() as mp_pure:
        mp_pure.setenv("HYDRA3_DISABLE_CPP_RANK_CUBE", "1")
        _, _, _, ef_pure = rt.cube_compress_two_stage_packed_np(
            worlds,
            wv,
            lw,
            phys,
            tok,
            k_w,
            seed_u64,
            temp=temp_val,
            shortlist_tile_faces=sl_faces,
            shortlist_has_non_discard=hnd,
            rank_cap_mode=True,
            use_action_diff_features=True,
            payoff=pay_custom,
            stage2_ctx_out=s2_nru_p,
            stage0_only=False,
            root_uids=None,
            mext=None,
        )
    assert float(np.max(np.abs(ef_nc - ef_pure))) <= 1.0e-6
    pn_nru = np.asarray(s2_nru_c["p_norm"], dtype=np.float64)
    ca_nru = np.asarray(s2_nru_c["ctrl_all"], dtype=np.float64)
    assert float(np.max(np.abs(pn_nru - np.asarray(s2_nru_p["p_norm"])))) <= 1.0e-11
    assert float(np.max(np.abs(ca_nru - np.asarray(s2_nru_p["ctrl_all"])))) <= 1.0e-11
    # Pathwise moment conservation on both Stage-0 and Stage-1 (incl. unpadded mixed root 2 -C_0).
    for g_i in range(g_sz - 2):
        idx_s0 = w_nc[g_i, :k0, 0, 0].astype(np.intp)
        idx_s1 = w_nc[g_i, k0:, 0, 0].astype(np.intp)
        w_s0 = 2.0 * wt_nc[g_i, :k0]
        w_s1 = 2.0 * wt_nc[g_i, k0:]
        for col in (1, 2, 3):
            diff_v = ca_nru[g_i, :, col] - ca_nru[g_i, :, 0]
            ex = float(pn_nru[g_i] @ diff_v)
            assert abs(float(w_s0 @ diff_v[idx_s0]) - ex) <= 1.0e-11
            assert abs(float(w_s1 @ diff_v[idx_s1]) - ex) <= 1.0e-11
        if g_i == 2:
            ex0 = float(pn_nru[2] @ (-ca_nru[2, :, 0]))
            assert abs(float(w_s0 @ (-ca_nru[2, idx_s0, 0])) - ex0) <= 1.0e-11
            assert abs(float(w_s1 @ (-ca_nru[2, idx_s1, 0])) - ex0) <= 1.0e-11
    # Stage-2 without root_uids still matches C++ vs Python (via rank_cube_compress_batch) <= 1e-11.
    s2_nru_py = {k: v for k, v in s2_nru_c.items() if k != "mext"}
    w_s2c, wv_s2c, wt_s2c = w_nc.copy(), wv_nc.copy(), wt_nc.copy()
    w_s2p, wv_s2p, wt_s2p = w_nc.copy(), wv_nc.copy(), wt_nc.copy()
    sc_nru = np.array([[0, 1], [2, 3], [0, 2]], dtype=np.int32)
    es_nc, eh_nc = rt.recompress_rank_cube_stage2_survivors_np(
        s2_nru_c,
        w_s2c,
        wv_s2c,
        wt_s2c,
        global_roots=[0, 1, 2],
        local_roots=[0, 1, 2],
        survivor_cols=sc_nru,
    )
    es_np, eh_np = rt.recompress_rank_cube_stage2_survivors_np(
        s2_nru_py,
        w_s2p,
        wv_s2p,
        wt_s2p,
        global_roots=[0, 1, 2],
        local_roots=[0, 1, 2],
        survivor_cols=sc_nru,
    )
    assert np.array_equal(w_s2c, w_s2p) and np.array_equal(wv_s2c, wv_s2p)
    assert float(np.max(np.abs(wt_s2c - wt_s2p))) <= 1.0e-11
    assert float(np.max(np.abs(es_nc - es_np))) <= 1.0e-11
    assert float(np.max(np.abs(eh_nc - eh_np))) <= 1.0e-11
