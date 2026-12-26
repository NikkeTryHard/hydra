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
    _batch_box_flight_np,
    _batch_reduce_groups_np,
    _box_flight_tableau_window_1d,
    _compress_batch_box_split_hetero_band,
    _compress_batch_box_split_same_r,
    _compress_batch_tree_fast,
    _extract_independent_rows,
    _prune_globally_collinear_cols,
    build_mahjong_compression_features_np,
    compress_worlds_two_stage_np,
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
