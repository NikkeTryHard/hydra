"""Verification and multi-threaded throughput suite for v8_joint_dfa nanobind bindings.

Covers all three `_mahcu_tpu_ext` Report #5 scarcity-tilted 3-seat exact joint DFA entrypoints:
1. `scarcity_sample_3seat_batch`: exact tile conservation, exact `rc_o`, `0%` furiten across
   all four modes (`scarcity_seq`, `scarcity_imh`, `scarcity_imh_gibbs`, `scarcity_rej`), plus
   bit-exact deterministic parity between `num_threads=1` and `num_threads=4`.
2. `eval_3seat_pseudolikelihood_batch`: exact central finite-difference gradient parity
   (`max_abs_err < 1e-8`) across tenpai, bag, and genbutsu-constrained seats, plus multi-thread
   determinism and invalid-table handling.
3. `fast_exact_non_furiten_tenpai_batch`: exact 29.30 KiB 4+5 half-suit witness parity on
   Ryanmen `{3m, 6m}`, 4-copy dead wait (`1111234m 111p 111s`), Kokushi 13-wait, seam-crossing,
   Chiitoitsu-only, and open tenpai hands.
4. Multi-threaded throughput benchmark: `G=64` roots x `K=192` worlds = `12,288` conserved 3-seat
   worlds on `16` (and `18` when available) CPU threads, printing exact `ms/root` and `worlds/s`.
"""

from __future__ import annotations

import importlib
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))
for _ext_dir in (_REPO_ROOT / "build" / "hydra3-tpu", _TPU_PKG_ROOT / "cpp" / "build"):
    if _ext_dir.is_dir() and str(_ext_dir) not in sys.path:
        sys.path.append(str(_ext_dir))

_ORPHAN_FACES = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)
_ALL_MODES = ("scarcity_seq", "scarcity_imh", "scarcity_imh_gibbs", "scarcity_rej")


def _import_mext() -> Any:
    return importlib.import_module("_mahcu_tpu_ext")


def _mask_from_faces(*faces: int) -> np.uint64:
    mask = 0
    for face in faces:
        mask |= 1 << face
    return np.uint64(mask)


def _build_diverse_roots(seed: int = 20260401) -> dict[str, np.ndarray]:
    """Construct 8 conserved roots covering Riichi+genbutsu, non-zero seat order, and open melds."""
    rng = np.random.default_rng(seed)
    g_count = 8
    supply = np.full((g_count, 34), 3, dtype=np.uint8)
    for g in range(g_count):
        boost_idx = rng.choice(34, size=8, replace=False)
        drop_idx = rng.choice(34, size=6, replace=False)
        supply[g, boost_idx] = np.uint8(4)
        supply[g, drop_idx] = np.uint8(2)

    rc_o = np.array(
        [
            [13, 13, 13],
            [13, 13, 13],
            [13, 13, 13],
            [13, 10, 13],
            [13, 10, 7],
            [10, 13, 7],
            [13, 10, 7],
            [13, 7, 4],
        ],
        dtype=np.int32,
    )
    tenpai_req = np.array(
        [
            [1, 0, 0],
            [1, 0, 0],
            [0, 0, 1],
            [0, 1, 0],
            [1, 1, 0],
            [0, 1, 1],
            [1, 1, 1],
            [1, 1, 1],
        ],
        dtype=np.uint8,
    )
    genbutsu = np.zeros((g_count, 3), dtype=np.uint64)
    genbutsu[0, 0] = _mask_from_faces(0, 2, 5, 10, 22, 27)
    genbutsu[1, 0] = _mask_from_faces(1, 4, 12, 19, 28, 31)
    genbutsu[2, 2] = _mask_from_faces(2, 5, 11, 14, 20, 29)
    genbutsu[3, 1] = _mask_from_faces(3, 6, 13, 23, 30)
    genbutsu[4, 0] = _mask_from_faces(0, 8, 9, 27)
    genbutsu[4, 1] = _mask_from_faces(4, 13, 22)
    genbutsu[5, 1] = _mask_from_faces(2, 11, 20, 32)
    genbutsu[5, 2] = _mask_from_faces(6, 15, 24)
    genbutsu[6, 0] = _mask_from_faces(1, 7, 16, 25, 33)
    genbutsu[7, 0] = _mask_from_faces(3, 12, 21)
    genbutsu[7, 1] = _mask_from_faces(5, 14, 23)

    theta = rng.uniform(-0.7, 0.7, size=(g_count, 3, 34)).astype(np.float64)
    return {
        "supply": np.ascontiguousarray(supply),
        "rc_o": np.ascontiguousarray(rc_o),
        "theta": np.ascontiguousarray(theta),
        "tenpai_req": np.ascontiguousarray(tenpai_req),
        "genbutsu": np.ascontiguousarray(genbutsu),
    }


def _assert_zero_furiten_and_conservation(
    mext: Any,
    out: dict[str, Any],
    supply: np.ndarray,
    rc_o: np.ndarray,
    tenpai_req: np.ndarray,
    genbutsu: np.ndarray,
) -> None:
    hands = np.asarray(out["hands_u8"], dtype=np.uint8)
    wall = np.asarray(out["wall_u8"], dtype=np.uint8)
    valid = np.asarray(out["valid_u8"], dtype=np.uint8)
    g_count, k_worlds = valid.shape
    assert hands.shape == (g_count, k_worlds, 3, 34)
    assert wall.shape == (g_count, k_worlds, 34)
    assert bool(np.all(valid == 1)), (
        f"Expected all worlds valid, got valid={valid.sum()}/{valid.size}"
    )

    conserved = hands.sum(axis=2, dtype=np.int32) + wall.astype(np.int32)
    assert np.array_equal(
        conserved, np.broadcast_to(supply[:, None, :].astype(np.int32), conserved.shape)
    )

    hand_totals = hands.sum(axis=3, dtype=np.int32)
    assert np.array_equal(hand_totals, np.broadcast_to(rc_o[:, None, :], hand_totals.shape))

    tenpai_hands: list[np.ndarray] = []
    tenpai_rc_o: list[np.ndarray] = []
    tenpai_gb: list[np.ndarray] = []
    for g in range(g_count):
        for seat in range(3):
            if tenpai_req[g, seat] == 0:
                continue
            tenpai_hands.append(hands[g, :, seat, :])
            tenpai_rc_o.append(np.full((k_worlds,), rc_o[g, seat], dtype=np.int32))
            tenpai_gb.append(np.full((k_worlds,), genbutsu[g, seat], dtype=np.uint64))

    if tenpai_hands:
        flat_h = np.ascontiguousarray(np.concatenate(tenpai_hands, axis=0), dtype=np.uint8)
        flat_r = np.ascontiguousarray(np.concatenate(tenpai_rc_o, axis=0), dtype=np.int32)
        flat_g = np.ascontiguousarray(np.concatenate(tenpai_gb, axis=0), dtype=np.uint64)
        acc = np.asarray(
            mext.fast_exact_non_furiten_tenpai_batch(flat_h, flat_r, flat_g), dtype=np.uint8
        )
        n_bad = int(np.sum(acc == 0))
        assert n_bad == 0, f"Detected {n_bad}/{acc.size} furiten or non-tenpai sampled hands!"


def test_1_scarcity_sample_all_modes_and_mt_determinism() -> None:
    """Verify conservation, rc_o, 0% furiten, weights, and 1T vs 4T determinism across all 4 modes."""
    mext = _import_mext()
    roots = _build_diverse_roots(seed=20260401)
    supply = roots["supply"]
    rc_o = roots["rc_o"]
    theta = roots["theta"]
    tenpai_req = roots["tenpai_req"]
    genbutsu = roots["genbutsu"]
    g_count = int(supply.shape[0])
    k_worlds = 32

    for mode in _ALL_MODES:
        out_1t = mext.scarcity_sample_3seat_batch(
            supply,
            rc_o,
            theta,
            tenpai_req,
            genbutsu,
            n_worlds=k_worlds,
            seed=424242,
            mode=mode,
            burn_in=8,
            n_chains=8,
            num_threads=1,
            delta=0.05,
        )
        out_4t = mext.scarcity_sample_3seat_batch(
            supply,
            rc_o,
            theta,
            tenpai_req,
            genbutsu,
            n_worlds=k_worlds,
            seed=424242,
            mode=mode,
            burn_in=8,
            n_chains=8,
            num_threads=4,
            delta=0.05,
        )

        for key in ("hands_u8", "wall_u8", "log_weight_f64", "valid_u8", "accept_rate_f64"):
            assert np.array_equal(out_1t[key], out_4t[key]), (
                f"Mode {mode}: 1T vs 4T mismatch on '{key}'"
            )

        assert out_1t["hands_u8"].dtype == np.uint8
        assert out_1t["wall_u8"].dtype == np.uint8
        assert out_1t["log_weight_f64"].dtype == np.float64
        assert out_1t["valid_u8"].dtype == np.uint8
        assert out_1t["accept_rate_f64"].dtype == np.float64
        assert out_1t["accept_rate_f64"].shape == (g_count,)
        assert isinstance(out_1t["elapsed_ms"], float)
        assert out_1t["elapsed_ms"] >= 0.0
        assert bool(np.all(out_1t["accept_rate_f64"] > 0.0))

        _assert_zero_furiten_and_conservation(mext, out_1t, supply, rc_o, tenpai_req, genbutsu)

        lw = np.asarray(out_1t["log_weight_f64"], dtype=np.float64)
        if mode == "scarcity_seq":
            assert bool(np.all(np.isfinite(lw)))
            assert float(np.max(np.abs(lw))) > 0.0
        else:
            assert bool(np.all(lw == 0.0)), f"Mode {mode}: expected zero log_weight_f64"

        print(
            f"PASS[test_1/{mode}]: G={g_count} K={k_worlds} | 1T==4T exact | "
            f"0% furiten | mean_acc={100.0 * float(np.mean(out_1t['accept_rate_f64'])):.2f}%"
        )

    # Verify default genbutsu_u64=None matches explicit all-zero genbutsu array.
    zeros_gb = np.zeros((g_count, 3), dtype=np.uint64)
    out_none = mext.scarcity_sample_3seat_batch(
        supply, rc_o, theta, tenpai_req, n_worlds=8, seed=77, mode="scarcity_imh", num_threads=2
    )
    out_zero = mext.scarcity_sample_3seat_batch(
        supply,
        rc_o,
        theta,
        tenpai_req,
        zeros_gb,
        n_worlds=8,
        seed=77,
        mode="scarcity_imh",
        num_threads=2,
    )
    for key in ("hands_u8", "wall_u8", "log_weight_f64", "valid_u8", "accept_rate_f64"):
        assert np.array_equal(out_none[key], out_zero[key])

    # Verify empty G=0 and K=0 calls return cleanly shaped arrays.
    empty_g = mext.scarcity_sample_3seat_batch(
        np.zeros((0, 34), dtype=np.uint8),
        np.zeros((0, 3), dtype=np.int32),
        np.zeros((0, 3, 34), dtype=np.float64),
        np.zeros((0, 3), dtype=np.uint8),
        n_worlds=16,
        seed=1,
    )
    assert empty_g["hands_u8"].shape == (0, 16, 3, 34)
    assert empty_g["wall_u8"].shape == (0, 16, 34)
    assert empty_g["accept_rate_f64"].shape == (0,)

    empty_k = mext.scarcity_sample_3seat_batch(supply, rc_o, theta, tenpai_req, n_worlds=0, seed=1)
    assert empty_k["hands_u8"].shape == (g_count, 0, 3, 34)
    assert empty_k["valid_u8"].shape == (g_count, 0)


def test_2_pseudolikelihood_exact_finite_diff_grad_parity() -> None:
    """Verify exact L_PL analytical gradients vs central finite differences (< 1e-8) across seats."""
    mext = _import_mext()
    rng = np.random.default_rng(20260402)
    g_count = 4
    supply = np.full((g_count, 34), 3, dtype=np.uint8)
    for g in range(g_count):
        supply[g, rng.choice(34, size=10, replace=False)] = np.uint8(4)

    rc_o = np.array(
        [
            [13, 13, 13],
            [13, 10, 13],
            [13, 7, 4],
            [13, 10, 7],
        ],
        dtype=np.int32,
    )
    tenpai_req = np.array(
        [
            [1, 0, 0],
            [1, 1, 0],
            [1, 1, 1],
            [0, 0, 0],
        ],
        dtype=np.uint8,
    )
    genbutsu = np.zeros((g_count, 3), dtype=np.uint64)
    genbutsu[0, 0] = _mask_from_faces(0, 2, 5, 11, 20, 27)
    genbutsu[1, 0] = _mask_from_faces(1, 6, 15, 24)
    genbutsu[1, 1] = _mask_from_faces(3, 12, 21, 30)
    genbutsu[2, 0] = _mask_from_faces(4, 13, 22, 31)

    theta = rng.uniform(-0.8, 0.8, size=(g_count, 3, 34)).astype(np.float64)

    sampled = mext.scarcity_sample_3seat_batch(
        supply,
        rc_o,
        theta,
        tenpai_req,
        genbutsu,
        n_worlds=1,
        seed=90909,
        mode="scarcity_imh",
        burn_in=8,
        n_chains=1,
        num_threads=1,
    )
    assert bool(np.all(sampled["valid_u8"] == 1))
    hands = np.ascontiguousarray(sampled["hands_u8"][:, 0, :, :], dtype=np.uint8)
    wall = np.ascontiguousarray(sampled["wall_u8"][:, 0, :], dtype=np.uint8)

    pl_1t = mext.eval_3seat_pseudolikelihood_batch(
        hands, wall, theta, tenpai_req, genbutsu, num_threads=1
    )
    pl_4t = mext.eval_3seat_pseudolikelihood_batch(
        hands, wall, theta, tenpai_req, genbutsu, num_threads=4
    )
    for key in ("nll_pl_f64", "seat_nll_f64", "grad_theta_f64", "valid_u8"):
        assert np.array_equal(pl_1t[key], pl_4t[key]), f"PL 1T vs 4T mismatch on '{key}'"

    assert bool(np.all(pl_1t["valid_u8"] == 1))
    nll_pl = np.asarray(pl_1t["nll_pl_f64"], dtype=np.float64)
    seat_nll = np.asarray(pl_1t["seat_nll_f64"], dtype=np.float64)
    grad_ana = np.asarray(pl_1t["grad_theta_f64"], dtype=np.float64)

    assert np.allclose(seat_nll.sum(axis=1), nll_pl, atol=1e-12, rtol=0.0)
    # Sum of expected tile counts equals rc_o == sum(h_i), so sum_f grad_theta[g, s, f] == 0.
    grad_row_sum = float(np.max(np.abs(grad_ana.sum(axis=2))))
    assert grad_row_sum < 1e-11, f"Expected zero-sum theta gradients per seat, got {grad_row_sum}"

    # Batch all 2 * G * 3 * 34 central finite-difference perturbations in one multi-threaded call.
    eps = 1e-6
    n_coords = 3 * 34
    total_pert = g_count * n_coords * 2
    hands_p = np.empty((total_pert, 3, 34), dtype=np.uint8)
    wall_p = np.empty((total_pert, 34), dtype=np.uint8)
    theta_p = np.empty((total_pert, 3, 34), dtype=np.float64)
    tenpai_p = np.empty((total_pert, 3), dtype=np.uint8)
    gb_p = np.empty((total_pert, 3), dtype=np.uint64)

    idx = 0
    for g in range(g_count):
        for s in range(3):
            for f in range(34):
                for sign in (1.0, -1.0):
                    hands_p[idx] = hands[g]
                    wall_p[idx] = wall[g]
                    theta_p[idx] = theta[g]
                    theta_p[idx, s, f] += sign * eps
                    tenpai_p[idx] = tenpai_req[g]
                    gb_p[idx] = genbutsu[g]
                    idx += 1

    pl_pert = mext.eval_3seat_pseudolikelihood_batch(
        hands_p, wall_p, theta_p, tenpai_p, gb_p, num_threads=4
    )
    assert bool(np.all(pl_pert["valid_u8"] == 1))
    nll_pert = np.asarray(pl_pert["nll_pl_f64"], dtype=np.float64).reshape(g_count, 3, 34, 2)
    grad_fd = (nll_pert[:, :, :, 0] - nll_pert[:, :, :, 1]) / (2.0 * eps)

    max_abs_err = float(np.max(np.abs(grad_ana - grad_fd)))
    assert max_abs_err < 1e-8, f"L_PL finite-diff max_abs_err={max_abs_err:.3e} >= 1e-8"

    # Verify invalid conservation (face count > 4) fails cleanly with valid_u8 == 0 and zero grad.
    bad_wall = wall[:1].copy()
    bad_wall[0, 0] = np.uint8(5)
    bad_pl = mext.eval_3seat_pseudolikelihood_batch(
        hands[:1], bad_wall, theta[:1], tenpai_req[:1], genbutsu[:1], num_threads=1
    )
    assert int(bad_pl["valid_u8"][0]) == 0
    assert bool(np.isinf(bad_pl["nll_pl_f64"][0]))
    assert bool(np.all(bad_pl["grad_theta_f64"] == 0.0))

    print(
        f"PASS[test_2/pseudolikelihood]: G={g_count} ({g_count * n_coords} coords) | "
        f"max_abs_err={max_abs_err:.3e} (< 1e-8) | max_row_sum={grad_row_sum:.3e}"
    )


def test_3_fast_exact_non_furiten_tenpai_batch_parity() -> None:
    """Verify the 29.30 KiB 4+5 half-suit witness on canonical furiten, dead-wait, and Kokushi."""
    mext = _import_mext()

    # 1. Ryanmen {3m, 6m}: 4m5m + 111p + 111s + 111z + 22z
    h_ryanmen = np.zeros(34, dtype=np.uint8)
    h_ryanmen[3] = 1
    h_ryanmen[4] = 1
    h_ryanmen[9] = 3
    h_ryanmen[18] = 3
    h_ryanmen[27] = 3
    h_ryanmen[28] = 2

    # 2. 4-copy dead wait: 1111234m + 111p + 111s -> valid wait is {4m} ONLY (1m is dead)
    h_dead4 = np.zeros(34, dtype=np.uint8)
    h_dead4[0] = 4
    h_dead4[1] = 1
    h_dead4[2] = 1
    h_dead4[3] = 1
    h_dead4[9] = 3
    h_dead4[18] = 3

    # 3. Kokushi 13-wait: 1 copy of every terminal & honor
    h_kokushi13 = np.zeros(34, dtype=np.uint8)
    for orphan in _ORPHAN_FACES:
        h_kokushi13[orphan] = 1

    # 4. Seam-crossing 2x(345m) + 2x(456m) + tanki 5p -> wait {5p}
    h_seam = np.zeros(34, dtype=np.uint8)
    h_seam[2] = 2
    h_seam[3] = 4
    h_seam[4] = 4
    h_seam[5] = 2
    h_seam[13] = 1

    # 5. Chiitoitsu-only: 1122334m + 225588p -> wait {4m}
    h_chii = np.zeros(34, dtype=np.uint8)
    h_chii[0] = 2
    h_chii[1] = 2
    h_chii[2] = 2
    h_chii[3] = 1
    h_chii[10] = 2
    h_chii[13] = 2
    h_chii[16] = 2

    # 6. Open tenpai rc_o=7: 111m + 45p + 11z -> wait {3p, 6p}
    h_open7 = np.zeros(34, dtype=np.uint8)
    h_open7[0] = 3
    h_open7[12] = 1
    h_open7[13] = 1
    h_open7[27] = 2

    # 7. Non-tenpai hand (disconnected 13 tiles)
    h_noten = np.zeros(34, dtype=np.uint8)
    for face in (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 29, 31, 33):
        h_noten[face] = 1

    cases: list[tuple[str, np.ndarray, int, np.uint64, int]] = [
        ("ryanmen_G3m_reject", h_ryanmen, 13, _mask_from_faces(2), 0),
        ("ryanmen_G6m_reject", h_ryanmen, 13, _mask_from_faces(5), 0),
        ("ryanmen_G2m_accept", h_ryanmen, 13, _mask_from_faces(1), 1),
        ("ryanmen_G0_accept", h_ryanmen, 13, np.uint64(0), 1),
        ("dead4_G1m_accept", h_dead4, 13, _mask_from_faces(0), 1),
        ("dead4_G4m_reject", h_dead4, 13, _mask_from_faces(3), 0),
        ("kokushi13_G9s_reject", h_kokushi13, 13, _mask_from_faces(26), 0),
        ("kokushi13_G1m_reject", h_kokushi13, 13, _mask_from_faces(0), 0),
        ("kokushi13_G5m_accept", h_kokushi13, 13, _mask_from_faces(4), 1),
        ("kokushi13_G0_accept", h_kokushi13, 13, np.uint64(0), 1),
        ("seam_G5p_reject", h_seam, 13, _mask_from_faces(13), 0),
        ("seam_G4m_accept", h_seam, 13, _mask_from_faces(3), 1),
        ("chii_G4m_reject", h_chii, 13, _mask_from_faces(3), 0),
        ("chii_G1m_accept", h_chii, 13, _mask_from_faces(0), 1),
        ("open7_G3p_reject", h_open7, 7, _mask_from_faces(11), 0),
        ("open7_G2p_accept", h_open7, 7, _mask_from_faces(10), 1),
        ("noten_G0_reject", h_noten, 13, np.uint64(0), 0),
    ]

    hands_arr = np.ascontiguousarray(np.stack([c[1] for c in cases], axis=0), dtype=np.uint8)
    rc_o_arr = np.ascontiguousarray(np.array([c[2] for c in cases], dtype=np.int32))
    gb_arr = np.ascontiguousarray(np.array([c[3] for c in cases], dtype=np.uint64))
    expected = np.array([c[4] for c in cases], dtype=np.uint8)

    got = np.asarray(mext.fast_exact_non_furiten_tenpai_batch(hands_arr, rc_o_arr, gb_arr))
    assert got.dtype == np.uint8
    assert got.shape == (len(cases),)
    for i, (label, _, _, _, exp) in enumerate(cases):
        assert int(got[i]) == int(exp), (
            f"Witness mismatch on '{label}': got={got[i]} expected={exp}"
        )
    assert np.array_equal(got, expected)

    # Verify allow_chiitoi=False and allow_kokushi=False toggles plus genbutsu_u64=None default.
    chii_no_toggle = np.asarray(
        mext.fast_exact_non_furiten_tenpai_batch(
            h_chii[None, :], np.array([13], dtype=np.int32), allow_chiitoi=False, allow_kokushi=True
        )
    )
    assert int(chii_no_toggle[0]) == 0

    koku_no_toggle = np.asarray(
        mext.fast_exact_non_furiten_tenpai_batch(
            h_kokushi13[None, :],
            np.array([13], dtype=np.int32),
            allow_chiitoi=True,
            allow_kokushi=False,
        )
    )
    assert int(koku_no_toggle[0]) == 0

    ryanmen_default_gb = np.asarray(
        mext.fast_exact_non_furiten_tenpai_batch(h_ryanmen[None, :], np.array([13], dtype=np.int32))
    )
    assert int(ryanmen_default_gb[0]) == 1

    print(f"PASS[test_3/half_suit_witness]: {len(cases)} edge cases + toggles exact")


def test_4_multithreaded_throughput_benchmark() -> None:
    """Benchmark G=64 roots x K=192 worlds (12,288 conserved worlds) on 16 and 18 CPU threads."""
    mext = _import_mext()
    rng = np.random.default_rng(20260404)
    g_count = 64
    k_worlds = 192
    total_worlds = g_count * k_worlds

    supply = np.full((g_count, 34), 3, dtype=np.uint8)
    for g in range(g_count):
        supply[g, rng.choice(34, size=6, replace=False)] = np.uint8(4)
        supply[g, rng.choice(34, size=10, replace=False)] = np.uint8(2)

    rc_o = np.full((g_count, 3), 13, dtype=np.int32)
    tenpai_req = np.zeros((g_count, 3), dtype=np.uint8)
    genbutsu = np.zeros((g_count, 3), dtype=np.uint64)
    for g in range(g_count):
        riichi_seat = g % 3
        tenpai_req[g, riichi_seat] = np.uint8(1)
        if g % 2 == 1:
            gb_faces = rng.choice(34, size=6, replace=False)
            genbutsu[g, riichi_seat] = _mask_from_faces(*(int(x) for x in gb_faces))

    theta = rng.uniform(-0.7, 0.7, size=(g_count, 3, 34)).astype(np.float64)

    hw_cpus = os.cpu_count() or 1
    thread_configs = [16]
    if hw_cpus >= 18:
        thread_configs.append(18)

    for n_thr in thread_configs:
        eff_thr = min(n_thr, hw_cpus)
        # Warmup once so WorkPool threads, thread-local workspaces, and global DFAs are hot.
        warm = mext.scarcity_sample_3seat_batch(
            supply,
            rc_o,
            theta,
            tenpai_req,
            genbutsu,
            n_worlds=k_worlds,
            seed=1001,
            mode="scarcity_imh",
            burn_in=8,
            n_chains=16,
            num_threads=eff_thr,
            delta=0.05,
        )
        _assert_zero_furiten_and_conservation(mext, warm, supply, rc_o, tenpai_req, genbutsu)

        cpp_times_ms: list[float] = []
        wall_times_ms: list[float] = []
        last_out: dict[str, Any] = warm
        for rep in range(3):
            t0 = time.perf_counter()
            last_out = mext.scarcity_sample_3seat_batch(
                supply,
                rc_o,
                theta,
                tenpai_req,
                genbutsu,
                n_worlds=k_worlds,
                seed=2000 + rep,
                mode="scarcity_imh",
                burn_in=8,
                n_chains=16,
                num_threads=eff_thr,
                delta=0.05,
            )
            t1 = time.perf_counter()
            cpp_times_ms.append(float(last_out["elapsed_ms"]))
            wall_times_ms.append((t1 - t0) * 1000.0)

        med_cpp_ms = float(np.median(cpp_times_ms))
        med_wall_ms = float(np.median(wall_times_ms))
        ms_per_root = med_cpp_ms / float(g_count)
        worlds_per_sec = float(total_worlds) / (med_cpp_ms / 1000.0)
        mean_acc_pct = 100.0 * float(np.mean(last_out["accept_rate_f64"]))

        assert bool(np.all(last_out["valid_u8"] == 1))
        assert med_cpp_ms > 0.0
        assert mean_acc_pct > 25.0
        print(
            f"BENCH[test_4/scarcity_imh]: G={g_count} K={k_worlds} ({total_worlds} worlds) | "
            f"threads={eff_thr} | cpp={med_cpp_ms:.2f} ms (wall={med_wall_ms:.2f} ms) | "
            f"{ms_per_root:.3f} ms/root | {worlds_per_sec:,.0f} worlds/s | acc={mean_acc_pct:.1f}%"
        )


def main() -> int:
    test_1_scarcity_sample_all_modes_and_mt_determinism()
    test_2_pseudolikelihood_exact_finite_diff_grad_parity()
    test_3_fast_exact_non_furiten_tenpai_batch_parity()
    test_4_multithreaded_throughput_benchmark()
    print("ALL JOINT DFA NANOBIND TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
