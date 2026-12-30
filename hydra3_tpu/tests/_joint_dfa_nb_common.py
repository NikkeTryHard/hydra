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


__all__ = [
    "_ALL_MODES",
    "_ORPHAN_FACES",
    "_REPO_ROOT",
    "_TPU_PKG_ROOT",
    "Any",
    "Path",
    "_assert_conserved_4x37",
    "_assert_zero_furiten_and_conservation",
    "_build_diverse_roots",
    "_ext_dir",
    "_fold_hands_37_to_34",
    "_harvest_real_mahcu_roots",
    "_import_mext",
    "_mask_from_faces",
    "importlib",
    "np",
    "os",
    "sys",
    "time",
]
