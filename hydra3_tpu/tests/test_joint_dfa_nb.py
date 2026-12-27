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


def _harvest_real_mahcu_roots(
    mext: Any, bpool: Any
) -> dict[str, list[tuple[bytes, np.ndarray, np.ndarray, int]]]:
    """Harvest genuine MahCu states covering closed red-5, open melds, and Riichi opponents."""
    tables_dir = str(_REPO_ROOT / "mahcu" / "assets")
    n_games = 64
    pool = mext.MahCuTpuPool(
        tables_dir,
        batch_per_cohort=n_games,
        num_cohorts=1,
        num_threads=2,
        seed=20260720,
        privq_factorization_a=True,
        wire_version=mext.WIRE_VERSION_V73,
    )
    pool.reset_cohort(0, False, True)

    closed_red5: list[tuple[bytes, np.ndarray, np.ndarray, int]] = []
    open_by_rc: dict[int, tuple[bytes, np.ndarray, np.ndarray, int]] = {}
    riichi_roots: list[tuple[bytes, np.ndarray, np.ndarray, int]] = []

    acts = np.zeros((n_games,), dtype=np.int32)
    for step in range(220):
        views = pool.views(0)
        aids_bk = np.asarray(views["cand_action_id_bk"], dtype=np.int32)
        lc_b = np.asarray(views["legal_counts"], dtype=np.int32)

        if step >= 6 and (step % 4 == 0):
            sb_batch = [pool.get_state_bytes(0, g) for g in range(n_games)]
            meta = mext.sample_conserved_worlds_b1_b2_batch(bpool, sb_batch, K=0)
            unseen_all = np.asarray(meta["unseen_37"], dtype=np.int32)
            zone_all = np.asarray(meta["zone_sz"], dtype=np.int32)
            rmask_all = np.asarray(meta["riichi_mask"], dtype=np.int32)

            for g in range(n_games):
                z_opp = zone_all[g, :3]
                u37 = unseen_all[g]
                rm = int(rmask_all[g])
                if (
                    len(closed_red5) < 3
                    and rm == 0
                    and bool(np.all(z_opp == 13))
                    and int(u37[34]) == 1
                    and int(u37[4]) >= 2
                ):
                    closed_red5.append((sb_batch[g], u37.copy(), zone_all[g].copy(), rm))
                for rc_val in (10, 7, 4, 1):
                    if rc_val not in open_by_rc and bool(np.any(z_opp == rc_val)):
                        open_by_rc[rc_val] = (sb_batch[g], u37.copy(), zone_all[g].copy(), rm)
                if len(riichi_roots) < 2 and rm > 0:
                    riichi_roots.append((sb_batch[g], u37.copy(), zone_all[g].copy(), rm))

            if len(closed_red5) >= 2 and 10 in open_by_rc and 7 in open_by_rc and riichi_roots:
                break

        for g in range(n_games):
            lc = int(min(lc_b[g], 32))
            if lc <= 0:
                acts[g] = 0
                continue
            row = aids_bk[g, :lc]
            pick = int(row[step % lc])
            if g < 32:
                # Call-eager half: rapidly produce open-meld hands (rc_o in {10, 7, 4, 1}).
                call_mask = (row >= 75) & (row <= 83)
                if bool(np.any(call_mask)):
                    pick = int(row[call_mask][0])
                elif pick in (73, 74):
                    non_win = row[(row != 73) & (row != 74)]
                    if non_win.size > 0:
                        pick = int(non_win[step % non_win.size])
            else:
                # Riichi-eager half: keep hands closed and declare Riichi whenever legal.
                rii_mask = (row == 72) | ((row >= 87) & (row <= 124))
                if bool(np.any(rii_mask)):
                    pick = int(row[rii_mask][0])
                elif bool(np.any(row == 84)):
                    pick = 84
                elif pick in (73, 74):
                    non_win = row[(row != 73) & (row != 74)]
                    if non_win.size > 0:
                        pick = int(non_win[step % non_win.size])
            acts[g] = pick

        pool.step_and_encode(0, acts, encode_priv=False, auto_reset=True, skip_compact=True)

    return {
        "closed_red5": closed_red5,
        "open_melds": [open_by_rc[k] for k in sorted(open_by_rc, reverse=True)],
        "riichi": riichi_roots,
    }


def _assert_conserved_4x37(
    out: dict[str, Any],
    unseen_37: np.ndarray,
    zone_sz: np.ndarray,
    *,
    expect_zero_lw: bool | None = None,
) -> None:
    worlds = np.asarray(out["worlds_4x37"], dtype=np.uint8)
    valid = np.asarray(out["world_valid"], dtype=np.uint8)
    lw = np.asarray(out["log_weight_f64"], dtype=np.float64)
    acc = np.asarray(out["accept_rate_f64"], dtype=np.float64)
    g_cnt, k_cnt = valid.shape

    assert worlds.dtype == np.uint8 and bool(worlds.flags["C_CONTIGUOUS"])
    assert valid.dtype == np.uint8 and bool(valid.flags["C_CONTIGUOUS"])
    assert lw.dtype == np.float64 and bool(lw.flags["C_CONTIGUOUS"])
    assert acc.dtype == np.float64 and bool(acc.flags["C_CONTIGUOUS"])
    assert worlds.shape == (g_cnt, k_cnt, 4, 37)
    assert lw.shape == (g_cnt, k_cnt)
    assert acc.shape == (g_cnt,)
    assert isinstance(out["fallback_count"], int)
    assert isinstance(out["active_modes_total"], int)
    assert isinstance(out["raw_riichi_invalid"], int)
    assert bool(np.all(valid == 1)), f"Expected 100% valid worlds, got {valid.sum()}/{valid.size}"
    assert bool(np.all(np.isfinite(acc)))
    assert bool(np.all((acc >= 0.0) & (acc <= 1.0)))

    # Exact 37-tile conservation including red fives 0m/0p/0s (slots 34..36).
    col_sums = worlds.sum(axis=2, dtype=np.int32)
    assert np.array_equal(col_sums, np.broadcast_to(unseen_37[:, None, :], col_sums.shape)), (
        "37-tile conservation violated (including red fives 0m/0p/0s)"
    )

    # Exact opponent concealed hand sizes rc_o and residual wall size.
    row_sums = worlds.sum(axis=3, dtype=np.int32)
    assert np.array_equal(row_sums, np.broadcast_to(zone_sz[:, None, :], row_sums.shape)), (
        "Opponent rc_o / wall zone size conservation violated"
    )

    if expect_zero_lw is True:
        assert bool(np.all(lw == 0.0)), "Expected log_weight_f64 == 0.0 for scarcity_imh"
    elif expect_zero_lw is False:
        assert bool(np.all(np.isfinite(lw))), "Expected finite log_weight_f64 for scarcity_seq"
        assert float(np.max(np.abs(lw))) > 0.0


def _fold_hands_37_to_34(hands_37: np.ndarray) -> np.ndarray:
    h34 = hands_37[..., :34].astype(np.uint8, copy=True)
    h34[..., 4] = (h34[..., 4].astype(np.int32) + hands_37[..., 34].astype(np.int32)).astype(
        np.uint8
    )
    h34[..., 13] = (h34[..., 13].astype(np.int32) + hands_37[..., 35].astype(np.int32)).astype(
        np.uint8
    )
    h34[..., 22] = (h34[..., 22].astype(np.int32) + hands_37[..., 36].astype(np.int32)).astype(
        np.uint8
    )
    return np.ascontiguousarray(h34, dtype=np.uint8)


def test_sample_joint_dfa_worlds_batch() -> None:
    """Verify Stage-7 L_PL Scarcity Joint DFA world sampling binding across real MahCu states."""
    mext = _import_mext()
    tables_dir = str(_REPO_ROOT / "mahcu" / "assets")
    bpool_4t = mext.BeliefSearchPool(
        tables_dir, batch_size=32, num_threads=4, wire_version=mext.WIRE_VERSION_V73
    )
    bpool_1t = mext.BeliefSearchPool(
        tables_dir, batch_size=32, num_threads=1, wire_version=mext.WIRE_VERSION_V73
    )

    harvested = _harvest_real_mahcu_roots(mext, bpool_4t)
    closed_red5 = harvested["closed_red5"]
    open_melds = harvested["open_melds"]
    riichi_roots = harvested["riichi"]
    assert len(closed_red5) >= 2, "Failed to harvest closed-hand red-5 MahCu states"
    assert len(open_melds) >= 2, "Failed to harvest open-meld MahCu states"

    # 1. Exact 37-tile conservation & rc_o (closed 13 + open melds) + 1T vs 4T determinism.
    diverse = closed_red5[:2] + open_melds + riichi_roots[:2]
    sb_div = [item[0] for item in diverse]
    u37_div = np.stack([item[1] for item in diverse], axis=0)
    zsz_div = np.stack([item[2] for item in diverse], axis=0)
    g_div = len(diverse)
    assert bool(np.any(zsz_div[:, :3] == 13))
    assert bool(np.any(zsz_div[:, :3] < 13))

    rng = np.random.default_rng(20260721)
    b1_div = np.ascontiguousarray(rng.uniform(0.1, 0.4, size=(g_div, 4, 37)), dtype=np.float32)
    b1_div /= np.sum(b1_div, axis=1, keepdims=True)
    b2_div = np.ascontiguousarray(rng.uniform(0.0, 0.01, size=(g_div, 3, 34)), dtype=np.float32)
    beta_bag = np.ascontiguousarray(rng.uniform(-0.1, 0.1, size=(34,)), dtype=np.float64)
    beta_tenpai = np.ascontiguousarray(rng.uniform(-0.1, 0.1, size=(34,)), dtype=np.float64)

    out_4t = mext.sample_joint_dfa_worlds_batch(
        bpool_4t,
        sb_div,
        b1_div,
        b2_div,
        K=32,
        seed=77701,
        b2_logit_bias=0.0,
        b2_is_nwm=False,
        alpha_bag=0.9785,
        alpha_tenpai=0.4271,
        beta_bag_34=beta_bag,
        beta_tenpai_34=beta_tenpai,
        mode="scarcity_imh",
        burn_in=6,
        n_chains=8,
        delta=0.25,
        non_riichi_genbutsu=True,
    )
    out_1t = mext.sample_joint_dfa_worlds_batch(
        bpool_1t,
        sb_div,
        b1_div,
        b2_div,
        K=32,
        seed=77701,
        b2_logit_bias=0.0,
        b2_is_nwm=False,
        alpha_bag=0.9785,
        alpha_tenpai=0.4271,
        beta_bag_34=beta_bag,
        beta_tenpai_34=beta_tenpai,
        mode="scarcity_imh",
        burn_in=6,
        n_chains=8,
        delta=0.25,
        non_riichi_genbutsu=True,
    )
    _assert_conserved_4x37(out_4t, u37_div, zsz_div, expect_zero_lw=True)
    assert out_4t["raw_riichi_invalid"] == 0
    assert out_4t["active_modes_total"] >= g_div
    for key in ("worlds_4x37", "world_valid", "log_weight_f64", "accept_rate_f64"):
        assert np.array_equal(out_4t[key], out_1t[key]), f"1T vs 4T mismatch on '{key}'"
    for key in ("fallback_count", "active_modes_total", "raw_riichi_invalid"):
        assert out_4t[key] == out_1t[key], f"1T vs 4T scalar mismatch on '{key}'"

    # Empty G=0 and K=0 edge cases.
    empty_g = mext.sample_joint_dfa_worlds_batch(bpool_4t, [], None, None, K=16, seed=1)
    assert empty_g["worlds_4x37"].shape == (0, 16, 4, 37)
    assert empty_g["world_valid"].shape == (0, 16)
    assert empty_g["log_weight_f64"].shape == (0, 16)
    assert empty_g["accept_rate_f64"].shape == (0,)
    assert empty_g["active_modes_total"] == 0

    empty_k = mext.sample_joint_dfa_worlds_batch(bpool_4t, sb_div, None, None, K=0, seed=1)
    assert empty_k["worlds_4x37"].shape == (g_div, 0, 4, 37)
    assert empty_k["world_valid"].shape == (g_div, 0)
    assert empty_k["active_modes_total"] == 0

    # 2. Non-Riichi P(tenpai) mixture: high NWM mass activates multiple modes & tenpai draws;
    # zero NWM mass keeps pure bag mode.
    nr_items = closed_red5[:2]
    sb_nr = [item[0] for item in nr_items]
    u37_nr = np.stack([item[1] for item in nr_items], axis=0)
    zsz_nr = np.stack([item[2] for item in nr_items], axis=0)

    b2_zero = np.zeros((2, 3, 34), dtype=np.float32)
    out_bag = mext.sample_joint_dfa_worlds_batch(
        bpool_4t, sb_nr, None, b2_zero, K=32, seed=77702, b2_is_nwm=True, mode="scarcity_imh"
    )
    _assert_conserved_4x37(out_bag, u37_nr, zsz_nr, expect_zero_lw=True)
    assert out_bag["active_modes_total"] == 2, (
        f"Zero NWM mass must activate only bag mode per root, got {out_bag['active_modes_total']}"
    )

    b2_mix = np.zeros((2, 3, 34), dtype=np.float32)
    b2_mix[:, 0, :] = np.float32(0.5 / 34.0)
    b2_mix[:, 1, :] = np.float32(0.5 / 34.0)
    out_mix = mext.sample_joint_dfa_worlds_batch(
        bpool_4t, sb_nr, None, b2_mix, K=32, seed=77702, b2_is_nwm=True, mode="scarcity_imh"
    )
    _assert_conserved_4x37(out_mix, u37_nr, zsz_nr, expect_zero_lw=True)
    assert out_mix["active_modes_total"] == 8, (
        f"Expected 4 active modes/root (8 total), got {out_mix['active_modes_total']}"
    )
    s0_h34_mix = _fold_hands_37_to_34(out_mix["worlds_4x37"][:, :, 0, :]).reshape(-1, 34)
    s0_rc_mix = np.full((s0_h34_mix.shape[0],), 13, dtype=np.int32)
    s0_ten_mix = np.asarray(
        mext.fast_exact_non_furiten_tenpai_batch(s0_h34_mix, s0_rc_mix), dtype=np.uint8
    )
    assert float(np.mean(s0_ten_mix)) >= 0.5, (
        f"Expected >= 50% seat-0 tenpai worlds under P(tenpai)=0.5, got {float(np.mean(s0_ten_mix)):.3f}"
    )

    # 3. Furiten-Riichi / tenpai empty-support fallback under impossible all-1 genbutsu mask.
    fb_items = (riichi_roots[:1] if riichi_roots else []) + closed_red5[:1]
    sb_fb = [item[0] for item in fb_items]
    u37_fb = np.stack([item[1] for item in fb_items], axis=0)
    zsz_fb = np.stack([item[2] for item in fb_items], axis=0)
    g_fb = len(fb_items)
    b2_fb = np.zeros((g_fb, 3, 34), dtype=np.float32)
    b2_fb[:, 0, :] = np.float32(1.0 / 34.0)
    gb_impossible = np.ones((g_fb, 3, 34), dtype=np.uint8)

    out_fb = mext.sample_joint_dfa_worlds_batch(
        bpool_4t,
        sb_fb,
        None,
        b2_fb,
        K=32,
        seed=77703,
        genbutsu_3x34=gb_impossible,
        b2_is_nwm=True,
        mode="scarcity_imh",
        non_riichi_genbutsu=True,
    )
    _assert_conserved_4x37(out_fb, u37_fb, zsz_fb, expect_zero_lw=True)
    assert out_fb["fallback_count"] > 0, "Expected genbutsu relaxation fallback_count > 0"
    assert out_fb["raw_riichi_invalid"] == 0, (
        "Genbutsu relaxation alone must keep Riichi tenpai valid (raw_riichi_invalid == 0)"
    )

    # 4. B1-weighted red-five (0m) physical lift vs uniform n_z.
    r5_item = closed_red5[0]
    sb_r5 = [r5_item[0]]
    u37_r5 = r5_item[1][None, :]
    zsz_r5 = r5_item[2][None, :]
    k_r5 = 256

    b1_unif = np.full((1, 4, 37), 0.25, dtype=np.float32)
    b1_skew = np.full((1, 4, 37), 0.25, dtype=np.float32)
    b1_skew[0, 0, 34] = np.float32(0.90)
    b1_skew[0, 0, 4] = np.float32(0.05)
    b1_skew[0, 1, 34] = np.float32(0.045)
    b1_skew[0, 1, 4] = np.float32(0.30)
    b1_skew[0, 2, 34] = np.float32(0.045)
    b1_skew[0, 2, 4] = np.float32(0.30)
    b1_skew[0, 3, 34] = np.float32(0.01)
    b1_skew[0, 3, 4] = np.float32(0.35)

    out_r5_unif = mext.sample_joint_dfa_worlds_batch(
        bpool_4t, sb_r5, b1_unif, None, K=k_r5, seed=77704, b2_is_nwm=True, mode="scarcity_imh"
    )
    out_r5_skew = mext.sample_joint_dfa_worlds_batch(
        bpool_4t, sb_r5, b1_skew, None, K=k_r5, seed=77704, b2_is_nwm=True, mode="scarcity_imh"
    )
    _assert_conserved_4x37(out_r5_unif, u37_r5, zsz_r5, expect_zero_lw=True)
    _assert_conserved_4x37(out_r5_skew, u37_r5, zsz_r5, expect_zero_lw=True)

    w_unif = out_r5_unif["worlds_4x37"][0]
    w_skew = out_r5_skew["worlds_4x37"][0]
    rate_unif = float(np.mean(w_unif[:, 0, 34]))
    rate_skew = float(np.mean(w_skew[:, 0, 34]))
    sup5m = float(int(u37_r5[0, 4]) + int(u37_r5[0, 34]))
    cond_unif_exp = float(np.mean((w_skew[:, 0, 4] + w_skew[:, 0, 34]) / sup5m))
    assert rate_skew > rate_unif + 0.08, (
        f"Expected skewed red-5m rate ({rate_skew:.3f}) >> uniform ({rate_unif:.3f})"
    )
    assert rate_skew > cond_unif_exp + 0.08, (
        f"Expected skewed red-5m rate ({rate_skew:.3f}) >> conditional n_z ({cond_unif_exp:.3f})"
    )

    # 5. Both mode="scarcity_imh" and mode="scarcity_seq" on real states.
    rmask_div = np.array([item[3] for item in diverse], dtype=np.int32)
    b2_seq = np.zeros((g_div, 3, 34), dtype=np.float32)
    b2_seq[rmask_div == 0, 0, :] = np.float32(0.5 / 34.0)
    out_seq = mext.sample_joint_dfa_worlds_batch(
        bpool_4t,
        sb_div,
        b1_div,
        b2_seq,
        K=32,
        seed=77705,
        b2_is_nwm=True,
        mode="scarcity_seq",
        delta=0.25,
    )
    _assert_conserved_4x37(out_seq, u37_div, zsz_div, expect_zero_lw=False)
    assert out_seq["raw_riichi_invalid"] == 0

    print(
        f"PASS[test_sample_joint_dfa_worlds_batch]: G={g_div} "
        f"(open_rc={sorted({int(x) for x in zsz_div[:, :3].ravel() if x < 13})}, "
        f"riichi={len(riichi_roots)}) | fb={out_fb['fallback_count']} | "
        f"red5m_skew={rate_skew:.3f} vs unif={rate_unif:.3f} (n_z={cond_unif_exp:.3f})"
    )


def test_sample_defensive_mis_and_4cell_batch() -> None:
    """Verify Report #6 A2+A3+A4+A5 marked_wait_4cell_batch and sample_defensive_mis_worlds_batch."""
    mext = _import_mext()

    # 1. marked_wait_4cell_batch: simplex sum, (f, g) swap symmetry, f == g diagonal, 1T == 4T.
    rng = np.random.default_rng(20260725)
    g_4c = 12
    supply_4c = np.full((g_4c, 34), 3, dtype=np.uint8)
    for g in range(g_4c):
        supply_4c[g, rng.choice(34, size=7, replace=False)] = np.uint8(4)
        supply_4c[g, rng.choice(34, size=6, replace=False)] = np.uint8(2)

    rc_o_4c = np.array([13, 13, 13, 13, 10, 10, 7, 7, 4, 4, 13, 13], dtype=np.int32)
    theta_4c = np.ascontiguousarray(rng.uniform(-0.6, 0.6, size=(g_4c, 34)), dtype=np.float64)
    gb_4c = np.zeros((g_4c,), dtype=np.uint64)
    gb_4c[0] = _mask_from_faces(0, 8, 27)
    gb_4c[1] = _mask_from_faces(1, 10, 19, 31)
    gb_4c[4] = _mask_from_faces(2, 11, 20)
    gb_4c[6] = _mask_from_faces(6, 15, 24)
    gb_4c[10] = _mask_from_faces(3, 12, 21)  # face_f[10] == 3 is inside genbutsu

    face_f_4c = np.array([3, 4, 12, 27, 4, 13, 5, 22, 1, 28, 3, 0], dtype=np.int32)
    face_g_4c = np.array([5, 13, 27, 31, 6, 22, 14, 29, 2, 32, 14, 8], dtype=np.int32)

    res_4c_1t = mext.marked_wait_4cell_batch(
        supply_4c, rc_o_4c, theta_4c, gb_4c, face_f_4c, face_g_4c, num_threads=1
    )
    res_4c_4t = mext.marked_wait_4cell_batch(
        supply_4c, rc_o_4c, theta_4c, gb_4c, face_f_4c, face_g_4c, num_threads=4
    )
    for key in ("probs_4", "valid_u8"):
        assert np.array_equal(res_4c_1t[key], res_4c_4t[key]), f"4cell 1T vs 4T mismatch on '{key}'"

    probs_4 = np.asarray(res_4c_1t["probs_4"], dtype=np.float64)
    valid_4c = np.asarray(res_4c_1t["valid_u8"], dtype=np.uint8)
    assert probs_4.dtype == np.float64 and bool(probs_4.flags["C_CONTIGUOUS"])
    assert valid_4c.dtype == np.uint8 and bool(valid_4c.flags["C_CONTIGUOUS"])
    assert probs_4.shape == (g_4c, 4)
    assert valid_4c.shape == (g_4c,)
    assert bool(np.all(valid_4c == 1)), f"Expected all 4cell rows valid, got {valid_4c}"
    assert bool(np.all(np.isfinite(probs_4)))
    assert bool(np.all((probs_4 >= 0.0) & (probs_4 <= 1.0)))
    assert np.allclose(probs_4.sum(axis=1), 1.0, atol=1e-12, rtol=0.0)
    # Row 10 has face_f in genbutsu, so p_fp_gn == 0 and p_fp_gp == 0 identically.
    assert float(probs_4[10, 1]) == 0.0 and float(probs_4[10, 3]) == 0.0

    # Symmetric swap (f, g) -> (g, f) swaps col 1 (p_fp_gn) and col 2 (p_fn_gp) to < 1e-12.
    res_swap = mext.marked_wait_4cell_batch(
        supply_4c, rc_o_4c, theta_4c, gb_4c, face_g_4c, face_f_4c, num_threads=4
    )
    assert bool(np.all(res_swap["valid_u8"] == 1))
    probs_swap = np.asarray(res_swap["probs_4"], dtype=np.float64)
    swap_err = float(np.max(np.abs(probs_swap[:, [0, 2, 1, 3]] - probs_4)))
    assert swap_err < 1e-12, f"4cell swap symmetry error {swap_err:.3e} >= 1e-12"

    # Diagonal f == g zeros cols 1 and 2 identically.
    res_diag = mext.marked_wait_4cell_batch(
        supply_4c, rc_o_4c, theta_4c, gb_4c, face_f_4c, face_f_4c, num_threads=4
    )
    assert bool(np.all(res_diag["valid_u8"] == 1))
    probs_diag = np.asarray(res_diag["probs_4"], dtype=np.float64)
    assert bool(np.all(probs_diag[:, 1] == 0.0))
    assert bool(np.all(probs_diag[:, 2] == 0.0))
    assert np.allclose(probs_diag[:, 0] + probs_diag[:, 3], 1.0, atol=1e-12, rtol=0.0)

    # Edge cases: genbutsu_u64=None matches zeros, G=0 empty batch, invalid rc_o/face.
    zeros_gb_4c = np.zeros((g_4c,), dtype=np.uint64)
    res_none_gb = mext.marked_wait_4cell_batch(
        supply_4c, rc_o_4c, theta_4c, None, face_f_4c, face_g_4c, num_threads=2
    )
    res_zero_gb = mext.marked_wait_4cell_batch(
        supply_4c, rc_o_4c, theta_4c, zeros_gb_4c, face_f_4c, face_g_4c, num_threads=2
    )
    assert np.array_equal(res_none_gb["probs_4"], res_zero_gb["probs_4"])
    assert np.array_equal(res_none_gb["valid_u8"], res_zero_gb["valid_u8"])

    empty_4c = mext.marked_wait_4cell_batch(
        np.zeros((0, 34), dtype=np.uint8),
        np.zeros((0,), dtype=np.int32),
        np.zeros((0, 34), dtype=np.float64),
        np.zeros((0,), dtype=np.uint64),
        np.zeros((0,), dtype=np.int32),
        np.zeros((0,), dtype=np.int32),
        num_threads=1,
    )
    assert empty_4c["probs_4"].shape == (0, 4)
    assert empty_4c["valid_u8"].shape == (0,)

    bad_4c = mext.marked_wait_4cell_batch(
        supply_4c[:2],
        np.array([5, 13], dtype=np.int32),
        theta_4c[:2],
        zeros_gb_4c[:2],
        np.array([3, -1], dtype=np.int32),
        np.array([5, 6], dtype=np.int32),
        num_threads=1,
    )
    assert bool(np.all(bad_4c["valid_u8"] == 0))
    assert bool(np.all(bad_4c["probs_4"] == 0.0))

    # 2. sample_defensive_mis_worlds_batch on real MahCu roots.
    tables_dir = str(_REPO_ROOT / "mahcu" / "assets")
    bpool_4t = mext.BeliefSearchPool(
        tables_dir, batch_size=32, num_threads=4, wire_version=mext.WIRE_VERSION_V73
    )
    bpool_1t = mext.BeliefSearchPool(
        tables_dir, batch_size=32, num_threads=1, wire_version=mext.WIRE_VERSION_V73
    )

    harvested = _harvest_real_mahcu_roots(mext, bpool_4t)
    closed_red5 = harvested["closed_red5"]
    open_melds = harvested["open_melds"]
    riichi_roots = harvested["riichi"]
    assert len(closed_red5) >= 2, "Failed to harvest closed-hand red-5 MahCu states"
    assert len(open_melds) >= 2, "Failed to harvest open-meld MahCu states"

    diverse = closed_red5[:2] + open_melds + riichi_roots[:2]
    sb_div = [item[0] for item in diverse]
    u37_div = np.stack([item[1] for item in diverse], axis=0)
    zsz_div = np.stack([item[2] for item in diverse], axis=0)
    rmask_div = np.array([item[3] for item in diverse], dtype=np.int32)
    g_div = len(diverse)

    b1_div = np.ascontiguousarray(rng.uniform(0.15, 0.35, size=(g_div, 4, 37)), dtype=np.float32)
    b1_div /= np.sum(b1_div, axis=1, keepdims=True)
    b2_div = np.zeros((g_div, 3, 34), dtype=np.float32)
    b2_div[:, 0, :] = np.float32(0.35 / 34.0)
    b2_div[:, 1, :] = np.float32(0.15 / 34.0)
    beta_bag = np.ascontiguousarray(rng.uniform(-0.08, 0.08, size=(34,)), dtype=np.float64)
    beta_tenpai = np.ascontiguousarray(rng.uniform(-0.08, 0.08, size=(34,)), dtype=np.float64)
    shortlist = np.ascontiguousarray(
        np.tile(np.array([2, 3, 5, 11, 12, -1], dtype=np.int32), (g_div, 1))
    )

    k_ord = 64
    k_ron = 32
    k_hv = 32
    k_tot = k_ord + k_ron + k_hv

    out_4t = mext.sample_defensive_mis_worlds_batch(
        bpool_4t,
        sb_div,
        b1_div,
        b2_div,
        shortlist,
        k_ordinary=k_ord,
        k_marked_ron=k_ron,
        k_marked_hv=k_hv,
        seed=88801,
        b2_logit_bias=0.0,
        b2_is_nwm=True,
        alpha_bag=0.9785,
        alpha_tenpai=0.4271,
        beta_bag_34=beta_bag,
        beta_tenpai_34=beta_tenpai,
        use_a2_mixture=True,
        scarcity_delta=0.25,
        non_riichi_genbutsu=True,
    )
    out_1t = mext.sample_defensive_mis_worlds_batch(
        bpool_1t,
        sb_div,
        b1_div,
        b2_div,
        shortlist,
        k_ordinary=k_ord,
        k_marked_ron=k_ron,
        k_marked_hv=k_hv,
        seed=88801,
        b2_logit_bias=0.0,
        b2_is_nwm=True,
        alpha_bag=0.9785,
        alpha_tenpai=0.4271,
        beta_bag_34=beta_bag,
        beta_tenpai_34=beta_tenpai,
        use_a2_mixture=True,
        scarcity_delta=0.25,
        non_riichi_genbutsu=True,
    )

    arr_keys = (
        "worlds_4x37",
        "world_valid",
        "log_w_mis_f64",
        "log_w_base_f64",
        "branch_id_u8",
        "in_e_u8",
        "in_v_u8",
        "p_e_f64",
        "p_v_f64",
        "target_seat_i32",
        "eff_g_mask_u64",
        "lam_f64",
    )
    scalar_keys = ("dead_end_count", "fallback_count", "raw_riichi_invalid")
    for key in arr_keys:
        assert np.array_equal(out_4t[key], out_1t[key]), f"MIS 1T vs 4T mismatch on '{key}'"
    for key in scalar_keys:
        assert out_4t[key] == out_1t[key], f"MIS 1T vs 4T scalar mismatch on '{key}'"
        assert isinstance(out_4t[key], int)

    worlds = np.asarray(out_4t["worlds_4x37"], dtype=np.uint8)
    valid = np.asarray(out_4t["world_valid"], dtype=np.uint8)
    log_w_mis = np.asarray(out_4t["log_w_mis_f64"], dtype=np.float64)
    log_w_base = np.asarray(out_4t["log_w_base_f64"], dtype=np.float64)
    branch_id = np.asarray(out_4t["branch_id_u8"], dtype=np.uint8)
    in_e = np.asarray(out_4t["in_e_u8"], dtype=np.uint8)
    in_v = np.asarray(out_4t["in_v_u8"], dtype=np.uint8)
    p_e = np.asarray(out_4t["p_e_f64"], dtype=np.float64)
    p_v = np.asarray(out_4t["p_v_f64"], dtype=np.float64)
    target_seat = np.asarray(out_4t["target_seat_i32"], dtype=np.int32)

    assert worlds.shape == (g_div, k_tot, 4, 37) and bool(worlds.flags["C_CONTIGUOUS"])
    assert valid.shape == (g_div, k_tot)
    assert log_w_mis.shape == (g_div, k_tot)
    assert log_w_base.shape == (g_div, k_tot)
    assert branch_id.shape == (g_div, k_tot)
    assert in_e.shape == (g_div, k_tot)
    assert in_v.shape == (g_div, k_tot)
    assert p_e.shape == (g_div,) and p_v.shape == (g_div,) and target_seat.shape == (g_div,)
    assert bool(np.all((target_seat >= 0) & (target_seat < 3)))
    assert bool(np.all((p_e >= 0.0) & (p_e <= 1.0)))
    assert bool(np.all((p_v >= 0.0) & (p_v <= p_e + 1e-12)))
    assert out_4t["raw_riichi_invalid"] == 0

    valid_mask = valid == 1
    invalid_mask = valid == 0
    assert int(np.sum(valid_mask)) >= (g_div * k_tot) // 2
    assert out_4t["dead_end_count"] == int(np.sum(invalid_mask))
    assert bool(np.all(np.isfinite(log_w_mis[valid_mask])))
    assert bool(np.all(np.isfinite(log_w_base[valid_mask])))
    if bool(np.any(invalid_mask)):
        assert bool(np.all(np.isneginf(log_w_mis[invalid_mask])))
        assert bool(np.all(np.isneginf(log_w_base[invalid_mask])))

    # Exact 37-tile conservation (including red-5s) and zone sizes on 100% of valid worlds.
    for g in range(g_div):
        vm_g = valid_mask[g]
        assert bool(np.any(vm_g)), f"Root {g} produced zero valid worlds"
        w_g = worlds[g, vm_g]
        col_sums = w_g.sum(axis=1, dtype=np.int32)
        row_sums = w_g.sum(axis=2, dtype=np.int32)
        assert np.array_equal(col_sums, np.broadcast_to(u37_div[g][None, :], col_sums.shape)), (
            f"Root {g}: 37-tile conservation violated (including red fives)"
        )
        assert np.array_equal(row_sums, np.broadcast_to(zsz_div[g][None, :], row_sums.shape)), (
            f"Root {g}: opponent rc_o / wall zone size conservation violated"
        )
        assert bool(np.all(in_e[g, vm_g] >= in_v[g, vm_g]))
        if int(rmask_div[g]) > 0:
            assert ((int(rmask_div[g]) >> int(target_seat[g])) & 1) != 0, (
                f"Root {g}: expected Riichi seat prioritized as target_seat, "
                f"got seat={target_seat[g]} rmask={rmask_div[g]}"
            )

    # Active HV roots (p_e > 0, p_v > 0) must cover all 3 branches {0, 1, 2}.
    active_hv = [g for g in range(g_div) if float(p_e[g]) > 1e-11 and float(p_v[g]) > 1e-11]
    assert active_hv, f"Expected >= 1 root with p_e > 0 and p_v > 0, got p_e={p_e}, p_v={p_v}"
    for g in active_hv:
        assert set(branch_id[g].tolist()) == {0, 1, 2}, (
            f"Root {g}: expected branch_id coverage {{0, 1, 2}}, got {set(branch_id[g].tolist())}"
        )
        b1_valid = (branch_id[g] == 1) & valid_mask[g]
        b2_valid = (branch_id[g] == 2) & valid_mask[g]
        assert bool(np.any(b1_valid)) and bool(np.all(in_e[g, b1_valid] == 1))
        assert bool(np.any(b2_valid))
        assert bool(np.all(in_e[g, b2_valid] == 1)) and bool(np.all(in_v[g, b2_valid] == 1))

    # Enrichment vs ordinary-only baseline (same total K = 128).
    out_ord = mext.sample_defensive_mis_worlds_batch(
        bpool_4t,
        sb_div,
        b1_div,
        b2_div,
        shortlist,
        k_ordinary=k_tot,
        k_marked_ron=0,
        k_marked_hv=0,
        seed=88801,
        b2_logit_bias=0.0,
        b2_is_nwm=True,
        alpha_bag=0.9785,
        alpha_tenpai=0.4271,
        beta_bag_34=beta_bag,
        beta_tenpai_34=beta_tenpai,
        use_a2_mixture=True,
        scarcity_delta=0.25,
        non_riichi_genbutsu=True,
    )
    assert bool(np.all(out_ord["branch_id_u8"] == 0))
    mis_e_cnt = int(np.sum(in_e[active_hv]))
    ord_e_cnt = int(np.sum(out_ord["in_e_u8"][active_hv]))
    mis_v_cnt = int(np.sum(in_v[active_hv]))
    ord_v_cnt = int(np.sum(out_ord["in_v_u8"][active_hv]))
    assert mis_e_cnt > ord_e_cnt, (
        f"Expected MIS in_e enrichment ({mis_e_cnt}) > ordinary ({ord_e_cnt})"
    )
    assert mis_v_cnt > ord_v_cnt, (
        f"Expected MIS in_v enrichment ({mis_v_cnt}) > ordinary ({ord_v_cnt})"
    )
    assert mis_v_cnt >= 16 * len(active_hv), (
        f"Expected substantial MIS in_v worlds across {len(active_hv)} active roots, got {mis_v_cnt}"
    )

    # 0% furiten on non-furiten Riichi seats (with explicit extra genbutsu faces).
    if riichi_roots:
        sb_rii = [item[0] for item in riichi_roots[:2]]
        zsz_rii = np.stack([item[2] for item in riichi_roots[:2]], axis=0)
        rm_rii = np.array([item[3] for item in riichi_roots[:2]], dtype=np.int32)
        g_rii = len(sb_rii)
        gb_extra = np.zeros((g_rii, 3, 34), dtype=np.uint8)
        gb_extra_mask = np.zeros((g_rii, 3), dtype=np.uint64)
        for g in range(g_rii):
            for s in range(3):
                if ((int(rm_rii[g]) >> s) & 1) != 0:
                    for f in (0, 8, 27):
                        gb_extra[g, s, f] = np.uint8(1)
                    gb_extra_mask[g, s] = _mask_from_faces(0, 8, 27)
        sl_rii = np.ascontiguousarray(
            np.tile(np.array([2, 3, 5, 11, 12, 14], dtype=np.int32), (g_rii, 1))
        )
        out_rii = mext.sample_defensive_mis_worlds_batch(
            bpool_4t,
            sb_rii,
            None,
            None,
            sl_rii,
            k_ordinary=32,
            k_marked_ron=16,
            k_marked_hv=16,
            seed=88802,
            genbutsu_3x34=gb_extra,
            b2_is_nwm=True,
        )
        assert out_rii["raw_riichi_invalid"] == 0
        assert out_rii["fallback_count"] == 0
        rii_w = np.asarray(out_rii["worlds_4x37"], dtype=np.uint8)
        rii_v = np.asarray(out_rii["world_valid"], dtype=np.uint8) == 1
        for g in range(g_rii):
            for s in range(3):
                if ((int(rm_rii[g]) >> s) & 1) == 0:
                    continue
                h34 = _fold_hands_37_to_34(rii_w[g, rii_v[g], s, :])
                rc_arr = np.full((h34.shape[0],), int(zsz_rii[g, s]), dtype=np.int32)
                gb_arr = np.full((h34.shape[0],), gb_extra_mask[g, s], dtype=np.uint64)
                acc = np.asarray(
                    mext.fast_exact_non_furiten_tenpai_batch(h34, rc_arr, gb_arr), dtype=np.uint8
                )
                assert int(np.sum(acc == 0)) == 0, (
                    f"Detected {int(np.sum(acc == 0))}/{acc.size} furiten/non-tenpai Riichi worlds"
                )

        # Impossible all-1 genbutsu on Riichi seat relaxes genbutsu without dropping tenpai.
        gb_all = np.ones((g_rii, 3, 34), dtype=np.uint8)
        out_rii_fb = mext.sample_defensive_mis_worlds_batch(
            bpool_4t,
            sb_rii,
            None,
            None,
            sl_rii,
            k_ordinary=16,
            k_marked_ron=8,
            k_marked_hv=8,
            seed=88803,
            genbutsu_3x34=gb_all,
            b2_is_nwm=True,
        )
        assert out_rii_fb["fallback_count"] > 0
        assert out_rii_fb["raw_riichi_invalid"] == 0

    # A2 mixture calibration toggle: use_a2_mixture=True boosts non-Riichi tenpai vs False.
    sb_a2 = [item[0] for item in closed_red5[:2]]
    b2_a2 = np.zeros((2, 3, 34), dtype=np.float32)
    b2_a2[:, 0, :] = np.float32(0.55 / 34.0)
    out_a2_on = mext.sample_defensive_mis_worlds_batch(
        bpool_4t,
        sb_a2,
        None,
        b2_a2,
        None,
        k_ordinary=64,
        k_marked_ron=0,
        k_marked_hv=0,
        seed=88804,
        b2_is_nwm=True,
        use_a2_mixture=True,
    )
    out_a2_off = mext.sample_defensive_mis_worlds_batch(
        bpool_4t,
        sb_a2,
        None,
        b2_a2,
        None,
        k_ordinary=64,
        k_marked_ron=0,
        k_marked_hv=0,
        seed=88804,
        b2_is_nwm=True,
        use_a2_mixture=False,
    )
    assert bool(np.all(out_a2_on["branch_id_u8"] == 0))
    assert bool(np.all(out_a2_on["p_e_f64"] == 0.0))
    assert bool(np.all(out_a2_on["p_v_f64"] == 0.0))

    h34_on = _fold_hands_37_to_34(out_a2_on["worlds_4x37"][out_a2_on["world_valid"] == 1, 0, :])
    h34_off = _fold_hands_37_to_34(out_a2_off["worlds_4x37"][out_a2_off["world_valid"] == 1, 0, :])
    rate_on = float(
        np.mean(
            mext.fast_exact_non_furiten_tenpai_batch(
                h34_on, np.full((h34_on.shape[0],), 13, dtype=np.int32)
            )
        )
    )
    rate_off = float(
        np.mean(
            mext.fast_exact_non_furiten_tenpai_batch(
                h34_off, np.full((h34_off.shape[0],), 13, dtype=np.int32)
            )
        )
    )
    assert rate_on > rate_off + 0.25, (
        f"Expected A2 mixture tenpai rate ({rate_on:.3f}) >> pure bag ({rate_off:.3f})"
    )

    # Empty G=0 batch returns cleanly shaped zero-length arrays.
    empty_mis = mext.sample_defensive_mis_worlds_batch(
        bpool_4t, [], None, None, None, k_ordinary=8, k_marked_ron=4, k_marked_hv=4, seed=1
    )
    assert empty_mis["worlds_4x37"].shape == (0, 16, 4, 37)
    assert empty_mis["world_valid"].shape == (0, 16)
    assert empty_mis["log_w_mis_f64"].shape == (0, 16)
    assert empty_mis["p_e_f64"].shape == (0,)
    assert empty_mis["target_seat_i32"].shape == (0,)
    assert empty_mis["eff_g_mask_u64"].shape == (0,)
    assert empty_mis["eff_g_mask_u64"].dtype == np.uint64
    assert empty_mis["lam_f64"].shape == (0, 3)
    assert empty_mis["lam_f64"].dtype == np.float64
    assert empty_mis["dead_end_count"] == 0

    print(
        f"PASS[test_sample_defensive_mis_and_4cell_batch]: 4cell_swap_err={swap_err:.2e} | "
        f"MIS G={g_div} active_hv={len(active_hv)} | in_e={mis_e_cnt} vs ord={ord_e_cnt} | "
        f"in_v={mis_v_cnt} vs ord={ord_v_cnt} | A2 tenpai={rate_on:.3f} vs bag={rate_off:.3f} | "
        f"dead={out_4t['dead_end_count']}"
    )


def test_w_true_self_consistency_and_mis_contract() -> None:
    """Verify Theorem #111 eff_g_mask/lam contract and exact w_true self-consistency identity."""
    mext = _import_mext()
    tables_dir = str(_REPO_ROOT / "mahcu" / "assets")
    bpool = mext.BeliefSearchPool(
        tables_dir, batch_size=32, num_threads=4, wire_version=mext.WIRE_VERSION_V73
    )

    harvested = _harvest_real_mahcu_roots(mext, bpool)
    closed_red5 = harvested["closed_red5"]
    open_melds = harvested["open_melds"]
    riichi_roots = harvested["riichi"]
    assert len(closed_red5) >= 2 and len(open_melds) >= 2

    diverse = closed_red5[:2] + open_melds + riichi_roots[:2]
    sb_div = [item[0] for item in diverse]
    rmask_div = np.array([item[3] for item in diverse], dtype=np.int32)
    g_div = len(diverse)
    rows = np.arange(g_div, dtype=np.int32)

    rng = np.random.default_rng(20261227)
    b1_div = np.ascontiguousarray(rng.uniform(0.15, 0.35, size=(g_div, 4, 37)), dtype=np.float32)
    b1_div /= np.sum(b1_div, axis=1, keepdims=True)
    b2_div = np.zeros((g_div, 3, 34), dtype=np.float32)
    b2_div[:, 0, :] = np.float32(0.35 / 34.0)
    b2_div[:, 1, :] = np.float32(0.15 / 34.0)
    beta_bag = np.ascontiguousarray(rng.uniform(-0.08, 0.08, size=(34,)), dtype=np.float64)
    beta_tenpai = np.ascontiguousarray(rng.uniform(-0.08, 0.08, size=(34,)), dtype=np.float64)
    shortlist = np.ascontiguousarray(
        np.tile(np.array([2, 3, 5, 11, 12, 14], dtype=np.int32), (g_div, 1))
    )

    # 1. Defensive MIS eff_g_mask_u64 + lam_f64 contract (128/32/32 -> lam[:, 0] >= 2/3).
    mis_kw: dict[str, Any] = {
        "k_ordinary": 128,
        "k_marked_ron": 32,
        "k_marked_hv": 32,
        "seed": 99101,
        "b2_logit_bias": 0.0,
        "b2_is_nwm": True,
        "alpha_bag": 0.9785,
        "alpha_tenpai": 0.4271,
        "beta_bag_34": beta_bag,
        "beta_tenpai_34": beta_tenpai,
        "use_a2_mixture": True,
        "scarcity_delta": 0.25,
        "non_riichi_genbutsu": True,
    }
    base_mis = mext.sample_defensive_mis_worlds_batch(
        bpool, sb_div, b1_div, b2_div, shortlist, **mis_kw
    )
    assert "w_true_log_w_base_f64" not in base_mis
    assert "w_true_log_w_mis_f64" not in base_mis
    assert "w_true_valid_u8" not in base_mis

    eff_g = np.asarray(base_mis["eff_g_mask_u64"], dtype=np.uint64)
    lam = np.asarray(base_mis["lam_f64"], dtype=np.float64)
    assert eff_g.shape == (g_div,) and eff_g.dtype == np.uint64
    assert bool(eff_g.flags["C_CONTIGUOUS"])
    assert bool(np.all((eff_g >> np.uint64(34)) == 0))
    assert lam.shape == (g_div, 3) and lam.dtype == np.float64
    assert bool(lam.flags["C_CONTIGUOUS"])
    assert bool(np.all(np.isfinite(lam))) and bool(np.all(lam >= 0.0))
    assert np.allclose(lam.sum(axis=-1), 1.0, atol=1e-12, rtol=0.0)
    assert bool(np.all(lam[:, 0] >= (2.0 / 3.0) - 1e-12)), f"lam[:, 0] < 2/3: {lam[:, 0]}"

    # 2. Defensive MIS exact self-consistency identity across ordinary (0) and marked (1/2) slots.
    mis_worlds = np.asarray(base_mis["worlds_4x37"], dtype=np.uint8)
    mis_valid = np.asarray(base_mis["world_valid"], dtype=np.uint8) == 1
    mis_bid = np.asarray(base_mis["branch_id_u8"], dtype=np.uint8)
    mis_lwb = np.asarray(base_mis["log_w_base_f64"], dtype=np.float64)
    mis_lwm = np.asarray(base_mis["log_w_mis_f64"], dtype=np.float64)

    pick_ord = np.zeros((g_div,), dtype=np.int32)
    pick_marked = np.zeros((g_div,), dtype=np.int32)
    for g in range(g_div):
        b0 = np.flatnonzero(mis_valid[g] & (mis_bid[g] == 0))
        assert b0.size > 0, f"Root {g}: expected >= 1 valid ordinary world"
        pick_ord[g] = int(b0[0])
        b2 = np.flatnonzero(mis_valid[g] & (mis_bid[g] == 2))
        b1 = np.flatnonzero(mis_valid[g] & (mis_bid[g] == 1))
        if b2.size > 0:
            pick_marked[g] = int(b2[0])
        elif b1.size > 0:
            pick_marked[g] = int(b1[0])
        else:
            pick_marked[g] = int(b0[-1])

    max_mis_base_err = 0.0
    max_mis_wt_err = 0.0
    for pick_k in (pick_ord, pick_marked):
        w_pick = np.ascontiguousarray(mis_worlds[rows, pick_k], dtype=np.uint8)
        out_wt = mext.sample_defensive_mis_worlds_batch(
            bpool, sb_div, b1_div, b2_div, shortlist, w_true_u8=w_pick, **mis_kw
        )
        assert np.array_equal(out_wt["worlds_4x37"], base_mis["worlds_4x37"])
        assert np.array_equal(out_wt["eff_g_mask_u64"], base_mis["eff_g_mask_u64"])
        assert np.array_equal(out_wt["lam_f64"], base_mis["lam_f64"])
        wt_val = np.asarray(out_wt["w_true_valid_u8"], dtype=np.uint8)
        wt_lwb = np.asarray(out_wt["w_true_log_w_base_f64"], dtype=np.float64)
        wt_lwm = np.asarray(out_wt["w_true_log_w_mis_f64"], dtype=np.float64)
        assert wt_val.shape == (g_div,) and bool(np.all(wt_val == 1))
        assert wt_lwb.shape == (g_div,) and wt_lwm.shape == (g_div,)
        err_base = float(np.max(np.abs(wt_lwb - mis_lwb[rows, pick_k])))
        err_mis = float(np.max(np.abs(wt_lwm - mis_lwm[rows, pick_k])))
        assert err_base <= 1e-12, f"MIS w_true log_w_base mismatch: {err_base:.3e}"
        assert err_mis <= 1e-12, f"MIS w_true log_w_mis mismatch: {err_mis:.3e}"
        max_mis_base_err = max(max_mis_base_err, err_base)
        max_mis_wt_err = max(max_mis_wt_err, err_mis)

    # 4D [G, 1, 4, 37] and folded [G, 4, 34] inputs plus infeasible all-zero w_true handling.
    w_pick_4d = np.ascontiguousarray(mis_worlds[rows, pick_marked][:, None, :, :], dtype=np.uint8)
    out_4d = mext.sample_defensive_mis_worlds_batch(
        bpool, sb_div, b1_div, b2_div, shortlist, w_true_u8=w_pick_4d, **mis_kw
    )
    assert bool(np.all(out_4d["w_true_valid_u8"] == 1))
    assert (
        float(np.max(np.abs(out_4d["w_true_log_w_mis_f64"] - mis_lwm[rows, pick_marked]))) <= 1e-12
    )

    w_pick_34 = _fold_hands_37_to_34(mis_worlds[rows, pick_ord])
    raised_34_hv = False
    try:
        mext.sample_defensive_mis_worlds_batch(
            bpool, sb_div, b1_div, b2_div, shortlist, w_true_u8=w_pick_34, **mis_kw
        )
    except ValueError:
        raised_34_hv = True
    assert raised_34_hv, "34-wide w_true_u8 with k_marked_hv > 0 must raise ValueError"

    mis_kw_no_hv = dict(mis_kw)
    mis_kw_no_hv["k_marked_hv"] = 0
    out_34 = mext.sample_defensive_mis_worlds_batch(
        bpool, sb_div, b1_div, b2_div, shortlist, w_true_u8=w_pick_34, **mis_kw_no_hv
    )
    assert bool(np.all(out_34["w_true_valid_u8"] == 1))
    assert float(np.max(np.abs(out_34["w_true_log_w_base_f64"] - mis_lwb[rows, pick_ord]))) <= 1e-12

    w_zero = np.zeros((g_div, 4, 37), dtype=np.uint8)
    out_zero = mext.sample_defensive_mis_worlds_batch(
        bpool, sb_div, b1_div, b2_div, shortlist, w_true_u8=w_zero, **mis_kw
    )
    assert bool(np.all(out_zero["w_true_valid_u8"] == 0))
    assert bool(np.all(out_zero["w_true_log_w_base_f64"] == 0.0))
    assert bool(np.all(out_zero["w_true_log_w_mis_f64"] == 0.0))

    # Post-relaxation genbutsu parity on Riichi roots with impossible all-1 genbutsu.
    if riichi_roots:
        sb_rii = [item[0] for item in riichi_roots[:2]]
        g_rii = len(sb_rii)
        gb_all = np.ones((g_rii, 3, 34), dtype=np.uint8)
        sl_rii = np.ascontiguousarray(
            np.tile(np.array([2, 3, 5, 11, 12, 14], dtype=np.int32), (g_rii, 1))
        )
        out_rlx = mext.sample_defensive_mis_worlds_batch(
            bpool,
            sb_rii,
            None,
            None,
            sl_rii,
            k_ordinary=32,
            k_marked_ron=8,
            k_marked_hv=8,
            seed=99102,
            genbutsu_3x34=gb_all,
            b2_is_nwm=True,
        )
        assert bool(np.all(out_rlx["eff_g_mask_u64"] == 0))
        rlx_v = np.asarray(out_rlx["world_valid"], dtype=np.uint8) == 1
        pick_r = np.array([int(np.flatnonzero(rlx_v[g])[0]) for g in range(g_rii)], dtype=np.int32)
        w_rlx = np.ascontiguousarray(
            out_rlx["worlds_4x37"][np.arange(g_rii), pick_r], dtype=np.uint8
        )
        out_rlx_wt = mext.sample_defensive_mis_worlds_batch(
            bpool,
            sb_rii,
            None,
            None,
            sl_rii,
            k_ordinary=32,
            k_marked_ron=8,
            k_marked_hv=8,
            seed=99102,
            genbutsu_3x34=gb_all,
            b2_is_nwm=True,
            w_true_u8=w_rlx,
        )
        assert bool(np.all(out_rlx_wt["w_true_valid_u8"] == 1))
        assert (
            float(
                np.max(
                    np.abs(
                        out_rlx_wt["w_true_log_w_mis_f64"]
                        - out_rlx["log_w_mis_f64"][np.arange(g_rii), pick_r]
                    )
                )
            )
            <= 1e-12
        )

    # 3. Joint-DFA scarcity_seq exact self-consistency (single-mode + multi-mode).
    b2_zero = np.zeros((g_div, 3, 34), dtype=np.float32)
    b2_multi = np.zeros((g_div, 3, 34), dtype=np.float32)
    b2_multi[rmask_div == 0, 0, :] = np.float32(0.5 / 34.0)

    max_jdfa_err = 0.0
    for b2_case in (b2_zero, b2_multi):
        seq_kw: dict[str, Any] = {
            "K": 32,
            "seed": 99103,
            "b2_logit_bias": 0.0,
            "b2_is_nwm": True,
            "alpha_bag": 0.9785,
            "alpha_tenpai": 0.4271,
            "beta_bag_34": beta_bag,
            "beta_tenpai_34": beta_tenpai,
            "mode": "scarcity_seq",
            "delta": 0.25,
            "non_riichi_genbutsu": True,
        }
        base_seq = mext.sample_joint_dfa_worlds_batch(bpool, sb_div, b1_div, b2_case, **seq_kw)
        assert "w_true_log_w_base_f64" not in base_seq
        assert "w_true_valid_u8" not in base_seq
        seq_v = np.asarray(base_seq["world_valid"], dtype=np.uint8) == 1
        seq_lw = np.asarray(base_seq["log_weight_f64"], dtype=np.float64)
        pick_last = np.array(
            [int(np.flatnonzero(seq_v[g])[-1]) for g in range(g_div)], dtype=np.int32
        )
        w_seq = np.ascontiguousarray(base_seq["worlds_4x37"][rows, pick_last], dtype=np.uint8)
        out_seq_wt = mext.sample_joint_dfa_worlds_batch(
            bpool, sb_div, b1_div, b2_case, w_true_u8=w_seq, **seq_kw
        )
        assert np.array_equal(out_seq_wt["worlds_4x37"], base_seq["worlds_4x37"])
        assert np.array_equal(out_seq_wt["log_weight_f64"], base_seq["log_weight_f64"])
        assert bool(np.all(out_seq_wt["w_true_valid_u8"] == 1))
        err_seq = float(
            np.max(np.abs(out_seq_wt["w_true_log_w_base_f64"] - seq_lw[rows, pick_last]))
        )
        assert err_seq <= 1e-12, f"Joint-DFA scarcity_seq w_true mismatch: {err_seq:.3e}"
        max_jdfa_err = max(max_jdfa_err, err_seq)

    # Infeasible all-zero w_true and G=0 empty shape check for Joint-DFA + MIS.
    out_seq_zero = mext.sample_joint_dfa_worlds_batch(
        bpool,
        sb_div,
        b1_div,
        b2_zero,
        K=16,
        seed=99104,
        b2_is_nwm=True,
        mode="scarcity_seq",
        w_true_u8=w_zero,
    )
    assert bool(np.all(out_seq_zero["w_true_valid_u8"] == 0))
    assert bool(np.all(out_seq_zero["w_true_log_w_base_f64"] == 0.0))

    empty_w = np.zeros((0, 4, 37), dtype=np.uint8)
    empty_mis_wt = mext.sample_defensive_mis_worlds_batch(
        bpool, [], None, None, None, k_ordinary=8, k_marked_ron=4, k_marked_hv=4, w_true_u8=empty_w
    )
    assert empty_mis_wt["w_true_log_w_base_f64"].shape == (0,)
    assert empty_mis_wt["w_true_log_w_mis_f64"].shape == (0,)
    assert empty_mis_wt["w_true_valid_u8"].shape == (0,)

    empty_seq_wt = mext.sample_joint_dfa_worlds_batch(
        bpool, [], None, None, K=8, mode="scarcity_seq", w_true_u8=empty_w
    )
    assert empty_seq_wt["w_true_log_w_base_f64"].shape == (0,)
    assert empty_seq_wt["w_true_valid_u8"].shape == (0,)

    print(
        f"PASS[test_w_true_self_consistency_and_mis_contract]: G={g_div} | "
        f"max_mis_base_err={max_mis_base_err:.2e} | max_mis_wt_err={max_mis_wt_err:.2e} | "
        f"max_jdfa_err={max_jdfa_err:.2e}"
    )


def test_drift_w74_2_scarcity_seq_unified_a2_regression() -> None:
    """Verify DRIFT-W74-2 fix: unified A2 mixture in scarcity_seq keeps single plan and tenpai mass."""
    mext = _import_mext()
    tables_dir = str(_REPO_ROOT / "mahcu" / "assets")
    bpool_4t = mext.BeliefSearchPool(
        tables_dir, batch_size=32, num_threads=4, wire_version=mext.WIRE_VERSION_V73
    )
    bpool_1t = mext.BeliefSearchPool(
        tables_dir, batch_size=32, num_threads=1, wire_version=mext.WIRE_VERSION_V73
    )

    harvested = _harvest_real_mahcu_roots(mext, bpool_4t)
    closed_red5 = harvested["closed_red5"]
    open_melds = harvested["open_melds"]
    riichi_roots = harvested["riichi"]
    assert len(closed_red5) >= 2 and len(open_melds) >= 2

    diverse = closed_red5[:2] + open_melds + riichi_roots[:2]
    sb_div = [item[0] for item in diverse]
    u37_div = np.stack([item[1] for item in diverse], axis=0)
    zsz_div = np.stack([item[2] for item in diverse], axis=0)
    rmask_div = np.array([item[3] for item in diverse], dtype=np.int32)
    g_div = len(diverse)
    rows = np.arange(g_div, dtype=np.int32)

    rng = np.random.default_rng(20261228)
    b1_div = np.ascontiguousarray(rng.uniform(0.15, 0.35, size=(g_div, 4, 37)), dtype=np.float32)
    b1_div /= np.sum(b1_div, axis=1, keepdims=True)
    b2_multi = np.zeros((g_div, 3, 34), dtype=np.float32)
    b2_multi[:, 0, :] = np.float32(0.5 / 34.0)
    b2_multi[:, 1, :] = np.float32(0.5 / 34.0)
    beta_bag = np.ascontiguousarray(rng.uniform(-0.08, 0.08, size=(34,)), dtype=np.float64)
    beta_tenpai = np.ascontiguousarray(rng.uniform(-0.08, 0.08, size=(34,)), dtype=np.float64)

    k_seq = 64
    seq_kw: dict[str, Any] = {
        "K": k_seq,
        "seed": 99201,
        "b2_logit_bias": 0.0,
        "b2_is_nwm": True,
        "alpha_bag": 0.9785,
        "alpha_tenpai": 0.4271,
        "beta_bag_34": beta_bag,
        "beta_tenpai_34": beta_tenpai,
        "mode": "scarcity_seq",
        "delta": 0.25,
        "non_riichi_genbutsu": True,
    }
    base_4t = mext.sample_joint_dfa_worlds_batch(bpool_4t, sb_div, b1_div, b2_multi, **seq_kw)
    base_1t = mext.sample_joint_dfa_worlds_batch(bpool_1t, sb_div, b1_div, b2_multi, **seq_kw)
    for key in ("worlds_4x37", "world_valid", "log_weight_f64", "accept_rate_f64"):
        assert np.array_equal(base_4t[key], base_1t[key]), f"scarcity_seq 1T vs 4T mismatch: {key}"
    assert base_4t["active_modes_total"] == g_div, (
        f"Expected unified A2 scarcity_seq active_modes_total == G ({g_div}), "
        f"got {base_4t['active_modes_total']}"
    )
    _assert_conserved_4x37(base_4t, u37_div, zsz_div, expect_zero_lw=False)
    assert base_4t["raw_riichi_invalid"] == 0

    seq_v = np.asarray(base_4t["world_valid"], dtype=np.uint8) == 1
    seq_lw = np.asarray(base_4t["log_weight_f64"], dtype=np.float64)
    pick_first = np.array([int(np.flatnonzero(seq_v[g])[0]) for g in range(g_div)], dtype=np.int32)
    pick_last = np.array([int(np.flatnonzero(seq_v[g])[-1]) for g in range(g_div)], dtype=np.int32)

    errs: list[float] = []
    for label, pick_k in (("first", pick_first), ("last", pick_last)):
        w_pick = np.ascontiguousarray(base_4t["worlds_4x37"][rows, pick_k], dtype=np.uint8)
        out_wt = mext.sample_joint_dfa_worlds_batch(
            bpool_4t, sb_div, b1_div, b2_multi, w_true_u8=w_pick, **seq_kw
        )
        assert np.array_equal(out_wt["worlds_4x37"], base_4t["worlds_4x37"])
        assert np.array_equal(out_wt["log_weight_f64"], base_4t["log_weight_f64"])
        assert bool(np.all(out_wt["w_true_valid_u8"] == 1))
        err = float(np.max(np.abs(out_wt["w_true_log_w_base_f64"] - seq_lw[rows, pick_k])))
        assert err <= 1e-12, f"DRIFT-W74-2 scarcity_seq pick_{label} mismatch: {err:.3e}"
        errs.append(err)

    # Under unified A2 mixture with p_ten = [0.5, 0.5, 0.0], softmax posterior mass on tenpai
    # worlds must stay calibrated (never collapsed < 0.01 by cross-mode log_A0_c scale drift).
    post_ten_vals: list[float] = []
    for g in range(g_div):
        if int(rmask_div[g]) != 0:
            continue
        lw_g = seq_lw[g]
        w_norm = np.exp(lw_g - float(np.max(lw_g)))
        w_norm /= float(np.sum(w_norm))
        for seat in (0, 1):
            h34_s = _fold_hands_37_to_34(base_4t["worlds_4x37"][g, :, seat, :])
            rc_s = np.full((k_seq,), int(zsz_div[g, seat]), dtype=np.int32)
            is_ten = np.asarray(
                mext.fast_exact_non_furiten_tenpai_batch(h34_s, rc_s), dtype=np.float64
            )
            post_ten = float(np.sum(w_norm * is_ten))
            assert post_ten > 0.05, (
                f"Root {g} seat {seat}: softmax posterior tenpai mass collapsed to {post_ten:.4f}"
            )
            if int(zsz_div[g, seat]) == 13:
                assert post_ten < 0.95, (
                    f"Root {g} seat {seat}: softmax posterior tenpai mass saturated at "
                    f"{post_ten:.4f}"
                )
            post_ten_vals.append(post_ten)

    assert len(post_ten_vals) >= 4
    print(
        f"PASS[test_drift_w74_2_scarcity_seq_unified_a2_regression]: G={g_div} "
        f"active_modes={base_4t['active_modes_total']} | err_first={errs[0]:.2e} "
        f"err_last={errs[1]:.2e} | post_tenpai_range=[{min(post_ten_vals):.3f}, "
        f"{max(post_ten_vals):.3f}]"
    )


def test_besag_clifford_imh_batch() -> None:
    """Verify Report #6 §9.3 / Lean #107-#108 zero-burn-in Besag-Clifford reversible-path IMH."""
    mext = _import_mext()
    tables_dir = str(_REPO_ROOT / "mahcu" / "assets")
    bpool_4t = mext.BeliefSearchPool(
        tables_dir, batch_size=32, num_threads=4, wire_version=mext.WIRE_VERSION_V73
    )
    bpool_1t = mext.BeliefSearchPool(
        tables_dir, batch_size=32, num_threads=1, wire_version=mext.WIRE_VERSION_V73
    )

    harvested = _harvest_real_mahcu_roots(mext, bpool_4t)
    closed_red5 = harvested["closed_red5"]
    open_melds = harvested["open_melds"]
    riichi_roots = harvested["riichi"]
    assert len(closed_red5) >= 2 and len(open_melds) >= 2

    diverse = closed_red5[:2] + open_melds + riichi_roots[:2]
    sb_div = [item[0] for item in diverse]
    u37_div = np.stack([item[1] for item in diverse], axis=0)
    zsz_div = np.stack([item[2] for item in diverse], axis=0)
    g_div = len(diverse)
    rows = np.arange(g_div, dtype=np.int32)

    rng = np.random.default_rng(20261229)
    b1_div = np.ascontiguousarray(rng.uniform(0.15, 0.35, size=(g_div, 4, 37)), dtype=np.float32)
    b1_div /= np.sum(b1_div, axis=1, keepdims=True)
    b2_div = np.zeros((g_div, 3, 34), dtype=np.float32)
    b2_div[:, 0, :] = np.float32(0.5 / 34.0)
    b2_div[:, 1, :] = np.float32(0.25 / 34.0)
    beta_bag = np.ascontiguousarray(rng.uniform(-0.08, 0.08, size=(34,)), dtype=np.float64)
    beta_tenpai = np.ascontiguousarray(rng.uniform(-0.08, 0.08, size=(34,)), dtype=np.float64)

    # 1. Missing w_true_u8 must raise ValueError/RuntimeError (including G=0).
    for sb_case in (sb_div, []):
        raised = False
        try:
            mext.sample_joint_dfa_worlds_batch(
                bpool_4t,
                sb_case,
                None,
                None,
                K=16,
                seed=99301,
                mode="besag_clifford_imh",
            )
        except (ValueError, RuntimeError):
            raised = True
        assert raised, f"mode='besag_clifford_imh' without w_true_u8 must raise (G={len(sb_case)})"

    # 2. Real non-Riichi MahCu roots with genuine extract_true_worlds_batch H* (4D [G, 1, 4, 37]).
    nr_items = [item for item in (closed_red5[:2] + open_melds) if item[3] == 0]
    assert len(nr_items) >= 2
    sb_nr = [item[0] for item in nr_items]
    u37_nr = np.stack([item[1] for item in nr_items], axis=0)
    zsz_nr = np.stack([item[2] for item in nr_items], axis=0)
    g_nr = len(nr_items)
    tw_nr = mext.extract_true_worlds_batch(sb_nr)
    w_true_nr = np.ascontiguousarray(tw_nr["worlds_4x37"], dtype=np.uint8)
    assert w_true_nr.shape == (g_nr, 1, 4, 37)

    b2_nr = np.zeros((g_nr, 3, 34), dtype=np.float32)
    b2_nr[:, 0, :] = np.float32(0.5 / 34.0)
    b2_nr[:, 1, :] = np.float32(0.5 / 34.0)
    out_bc_nr = mext.sample_joint_dfa_worlds_batch(
        bpool_4t,
        sb_nr,
        None,
        b2_nr,
        K=32,
        seed=99302,
        b2_is_nwm=True,
        alpha_bag=0.9785,
        alpha_tenpai=0.4271,
        beta_bag_34=beta_bag,
        beta_tenpai_34=beta_tenpai,
        mode="besag_clifford_imh",
        delta=0.25,
        non_riichi_genbutsu=True,
        w_true_u8=w_true_nr,
    )
    _assert_conserved_4x37(out_bc_nr, u37_nr, zsz_nr, expect_zero_lw=True)
    assert out_bc_nr["active_modes_total"] == g_nr
    assert bool(np.all(out_bc_nr["w_true_valid_u8"] == 1))
    assert bool(np.all(np.isfinite(out_bc_nr["w_true_log_w_base_f64"])))

    # Same unified A2 plan: w_true_log_w_base_f64 matches scarcity_seq to <= 1e-12.
    out_seq_nr = mext.sample_joint_dfa_worlds_batch(
        bpool_4t,
        sb_nr,
        None,
        b2_nr,
        K=8,
        seed=99302,
        b2_is_nwm=True,
        alpha_bag=0.9785,
        alpha_tenpai=0.4271,
        beta_bag_34=beta_bag,
        beta_tenpai_34=beta_tenpai,
        mode="scarcity_seq",
        delta=0.25,
        non_riichi_genbutsu=True,
        w_true_u8=w_true_nr,
    )
    assert bool(np.all(out_seq_nr["w_true_valid_u8"] == 1))
    cross_err = float(
        np.max(np.abs(out_bc_nr["w_true_log_w_base_f64"] - out_seq_nr["w_true_log_w_base_f64"]))
    )
    assert cross_err <= 1e-12, f"Besag-Clifford vs scarcity_seq w_true mismatch: {cross_err:.3e}"

    # 3. Full diverse roots (closed + open melds + Riichi): 1T vs 4T bit-determinism & conservation.
    ref_seq = mext.sample_joint_dfa_worlds_batch(
        bpool_4t,
        sb_div,
        b1_div,
        b2_div,
        K=8,
        seed=99303,
        b2_is_nwm=True,
        alpha_bag=0.9785,
        alpha_tenpai=0.4271,
        beta_bag_34=beta_bag,
        beta_tenpai_34=beta_tenpai,
        mode="scarcity_seq",
        delta=0.25,
        non_riichi_genbutsu=True,
    )
    ref_v = np.asarray(ref_seq["world_valid"], dtype=np.uint8) == 1
    pick_0 = np.array([int(np.flatnonzero(ref_v[g])[0]) for g in range(g_div)], dtype=np.int32)
    w_true_div = np.ascontiguousarray(ref_seq["worlds_4x37"][rows, pick_0], dtype=np.uint8)

    bc_kw: dict[str, Any] = {
        "K": 32,
        "seed": 99304,
        "b2_logit_bias": 0.0,
        "b2_is_nwm": True,
        "alpha_bag": 0.9785,
        "alpha_tenpai": 0.4271,
        "beta_bag_34": beta_bag,
        "beta_tenpai_34": beta_tenpai,
        "mode": "besag_clifford_imh",
        "burn_in": 8,
        "n_chains": 8,
        "delta": 0.25,
        "non_riichi_genbutsu": True,
        "w_true_u8": w_true_div,
    }
    bc_4t = mext.sample_joint_dfa_worlds_batch(bpool_4t, sb_div, b1_div, b2_div, **bc_kw)
    bc_1t = mext.sample_joint_dfa_worlds_batch(bpool_1t, sb_div, b1_div, b2_div, **bc_kw)
    for key in (
        "worlds_4x37",
        "world_valid",
        "log_weight_f64",
        "accept_rate_f64",
        "w_true_log_w_base_f64",
        "w_true_valid_u8",
    ):
        assert np.array_equal(bc_4t[key], bc_1t[key]), f"Besag-Clifford 1T vs 4T mismatch: {key}"
    for key in ("fallback_count", "active_modes_total", "raw_riichi_invalid"):
        assert bc_4t[key] == bc_1t[key], f"Besag-Clifford 1T vs 4T scalar mismatch: {key}"

    _assert_conserved_4x37(bc_4t, u37_div, zsz_div, expect_zero_lw=True)
    assert bc_4t["active_modes_total"] == g_div
    assert bc_4t["raw_riichi_invalid"] == 0
    assert bool(np.all(bc_4t["w_true_valid_u8"] == 1))
    assert bool(np.all(bc_4t["accept_rate_f64"] > 0.0))
    anchor_err = float(
        np.max(np.abs(bc_4t["w_true_log_w_base_f64"] - ref_seq["log_weight_f64"][rows, pick_0]))
    )
    assert anchor_err <= 1e-12, f"Besag-Clifford anchor log_w mismatch: {anchor_err:.3e}"

    # 4. Infeasible all-zero w_true -> w_true_valid_u8 == 0 + valid IMH fallback on unmodified spec.
    w_zero = np.zeros((g_div, 4, 37), dtype=np.uint8)
    bc_fb = mext.sample_joint_dfa_worlds_batch(
        bpool_4t,
        sb_div,
        b1_div,
        b2_div,
        K=32,
        seed=99305,
        b2_is_nwm=True,
        alpha_bag=0.9785,
        alpha_tenpai=0.4271,
        beta_bag_34=beta_bag,
        beta_tenpai_34=beta_tenpai,
        mode="besag_clifford_imh",
        burn_in=6,
        n_chains=8,
        delta=0.25,
        non_riichi_genbutsu=True,
        w_true_u8=w_zero,
    )
    _assert_conserved_4x37(bc_fb, u37_div, zsz_div, expect_zero_lw=True)
    assert bool(np.all(bc_fb["w_true_valid_u8"] == 0))
    assert bool(np.all(bc_fb["w_true_log_w_base_f64"] == 0.0))
    assert bc_fb["fallback_count"] >= g_div
    assert bc_fb["raw_riichi_invalid"] == 0

    # 5. G=0 and K=0 edge shapes.
    empty_g = mext.sample_joint_dfa_worlds_batch(
        bpool_4t,
        [],
        None,
        None,
        K=16,
        seed=1,
        mode="besag_clifford_imh",
        w_true_u8=np.zeros((0, 4, 37), dtype=np.uint8),
    )
    assert empty_g["worlds_4x37"].shape == (0, 16, 4, 37)
    assert empty_g["world_valid"].shape == (0, 16)
    assert empty_g["log_weight_f64"].shape == (0, 16)
    assert empty_g["accept_rate_f64"].shape == (0,)
    assert empty_g["w_true_log_w_base_f64"].shape == (0,)
    assert empty_g["w_true_valid_u8"].shape == (0,)
    assert empty_g["active_modes_total"] == 0

    empty_k = mext.sample_joint_dfa_worlds_batch(
        bpool_4t,
        sb_div,
        None,
        None,
        K=0,
        seed=1,
        mode="besag_clifford_imh",
        w_true_u8=w_true_div,
    )
    assert empty_k["worlds_4x37"].shape == (g_div, 0, 4, 37)
    assert empty_k["world_valid"].shape == (g_div, 0)
    assert empty_k["log_weight_f64"].shape == (g_div, 0)
    assert empty_k["accept_rate_f64"].shape == (g_div,)
    assert empty_k["w_true_log_w_base_f64"].shape == (g_div,)
    assert empty_k["w_true_valid_u8"].shape == (g_div,)
    assert empty_k["active_modes_total"] == 0

    print(
        f"PASS[test_besag_clifford_imh_batch]: G_nr={g_nr} G_div={g_div} | "
        f"1T==4T exact | cross_err={cross_err:.2e} | anchor_err={anchor_err:.2e} | "
        f"mean_acc={100.0 * float(np.mean(bc_4t['accept_rate_f64'])):.1f}% | "
        f"fb_zero={bc_fb['fallback_count']}"
    )


def main() -> int:
    test_1_scarcity_sample_all_modes_and_mt_determinism()
    test_2_pseudolikelihood_exact_finite_diff_grad_parity()
    test_3_fast_exact_non_furiten_tenpai_batch_parity()
    test_4_multithreaded_throughput_benchmark()
    test_sample_joint_dfa_worlds_batch()
    test_sample_defensive_mis_and_4cell_batch()
    test_w_true_self_consistency_and_mis_contract()
    test_drift_w74_2_scarcity_seq_unified_a2_regression()
    test_besag_clifford_imh_batch()
    print("ALL JOINT DFA NANOBIND TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
