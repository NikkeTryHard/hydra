"""Unit tests for opt-in 4-D / 7-D Bernoulli-Deviance Trust-Region EP integration."""

from __future__ import annotations

import importlib
import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

np = importlib.import_module("numpy")
pytest = importlib.import_module("pytest")
rt = importlib.import_module("hydra3_v8._runtime")
bfe = importlib.import_module("hydra3_v8.blind_fork_eval")
sv8 = importlib.import_module("hydra3_v8.search_v8_tpu")
_mod = importlib.import_module("hydra3_v8.bernoulli_ep")
bernoulli_deviance_trust_region_ep = _mod.bernoulli_deviance_trust_region_ep


def _encode_lr_masks_u32(lr_3_u64: np.ndarray) -> np.ndarray:
    """Encode `[..., 3]` uint64 legal-ron bitmasks into `[..., 3, 4]` uint32 physics words."""
    lr = np.asarray(lr_3_u64, dtype=np.uint64)
    phys = np.zeros((*lr.shape, 4), dtype=np.uint32)
    phys[..., 1] = (lr & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    lr_hi = ((lr >> np.uint64(32)) & np.uint64(3)).astype(np.uint32)
    phys[..., 2] = lr_hi << np.uint32(2)
    return phys


def _make_synthetic_batch(
    seed: int = 110,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    g_sz, k_sz = 3, 48
    lw_in = rng.normal(loc=0.0, scale=0.8, size=(g_sz, k_sz)).astype(np.float64)
    wv = np.ones((g_sz, k_sz), dtype=np.uint8)
    wv[0, -4:] = 0
    lw_in[0, -2:] = np.nan
    wv[2, -2:] = 0

    faces_pool = [0, 4, 13, 31, 32, 33]
    lr_3 = np.zeros((g_sz, k_sz, 3), dtype=np.uint64)
    for g in range(g_sz):
        for k in range(k_sz):
            for opp in range(3):
                mask = np.uint64(0)
                for f in faces_pool:
                    p_hit = 0.20 if (g == 0 and f in (4, 33)) else 0.12
                    if rng.random() < p_hit:
                        mask |= np.uint64(1) << np.uint64(f)
                lr_3[g, k, opp] = mask
    phys_u32 = _encode_lr_masks_u32(lr_3)

    lr_true_3 = np.zeros((g_sz, 3), dtype=np.uint64)
    lr_true_3[0, 1] = (np.uint64(1) << np.uint64(4)) | (np.uint64(1) << np.uint64(33))
    lr_true_3[1, 0] = np.uint64(1) << np.uint64(32)
    lr_true_3[2, 2] = np.uint64(1) << np.uint64(13)
    phys_true_u32 = _encode_lr_masks_u32(lr_true_3)

    b2_danger = np.full((g_sz, 3, 34), 0.02, dtype=np.float64)
    b2_danger[0, 0, 4] = 0.72
    b2_danger[0, 1, 33] = 0.65
    b2_danger[0, 2, 31] = 0.01
    b2_danger[2, 0, 13] = 0.40
    b2_danger[2, 2, 32] = 0.05

    sl_faces = np.asarray(
        [
            [4, 31, 33, 4],
            [-1, -1, -1, -1],
            [13, 32, -1, 0],
        ],
        dtype=np.int32,
    )
    return lw_in, wv, phys_u32, phys_true_u32, b2_danger, sl_faces


def _make_mixed_4d_7d_parity_batch(
    g_sz: int = 32,
    k_sz: int = 96,
    seed: int = 12307,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Construct mixed 4-D / 7-D batch covering active TR, zero-active roots, and invalid worlds."""
    rng = np.random.default_rng(seed)
    lw_in = rng.normal(loc=0.0, scale=0.85, size=(g_sz, k_sz)).astype(np.float64)
    wv = np.ones((g_sz, k_sz), dtype=np.uint8)

    # Root 0: invalid worlds + NaN in lw_in; Root 3: all-invalid zero-mass root.
    wv[0, -7:] = 0
    lw_in[0, -3:] = np.nan
    wv[3, :] = 0
    lw_in[3, :] = -np.inf
    for g in range(6, g_sz, 5):
        wv[g, -4:] = 0
        lw_in[g, -2:] = np.nan

    faces_pool = [0, 4, 8, 13, 18, 22, 31, 32, 33]
    lr_3 = np.zeros((g_sz, k_sz, 3), dtype=np.uint64)
    ten_3 = np.zeros((g_sz, k_sz, 3), dtype=bool)
    rii_3 = np.zeros((g_sz, k_sz, 3), dtype=bool)
    for g in range(g_sz):
        for opp in range(3):
            is_rii = (g == 1) or (g % 7 == 0 and opp == 0)
            if is_rii:
                rii_3[g, :, opp] = True
                ten_3[g, :, opp] = True
            else:
                p_t = 0.18 + 0.15 * opp
                ten_3[g, :, opp] = rng.random(k_sz) < p_t
            for k in range(k_sz):
                if ten_3[g, k, opp]:
                    mask = np.uint64(0)
                    for f in faces_pool:
                        if rng.random() < 0.24:
                            mask |= np.uint64(1) << np.uint64(f)
                    lr_3[g, k, opp] = mask

    phys_u32 = _encode_lr_masks_u32(lr_3)
    phys_u32[..., 2] |= ten_3.astype(np.uint32) << np.uint32(4)
    phys_u32[..., 2] |= rii_3.astype(np.uint32) << np.uint32(7)

    lr_true_3 = np.zeros((g_sz, 3), dtype=np.uint64)
    ten_true_3 = np.zeros((g_sz, 3), dtype=bool)
    rii_true_3 = np.zeros((g_sz, 3), dtype=bool)
    for g in range(g_sz):
        for opp in range(3):
            is_rii = (g == 1) or (g % 7 == 0 and opp == 0)
            rii_true_3[g, opp] = is_rii
            ten_true_3[g, opp] = True if is_rii else bool(rng.random() < 0.45)
            if ten_true_3[g, opp]:
                mask = np.uint64(0)
                for f in faces_pool:
                    if rng.random() < 0.30:
                        mask |= np.uint64(1) << np.uint64(f)
                lr_true_3[g, opp] = mask
    phys_true_u32 = _encode_lr_masks_u32(lr_true_3)
    phys_true_u32[..., 2] |= ten_true_3.astype(np.uint32) << np.uint32(4)
    phys_true_u32[..., 2] |= rii_true_3.astype(np.uint32) << np.uint32(7)

    b2_danger = rng.uniform(0.01, 0.22, size=(g_sz, 3, 34)).astype(np.float64)
    for g in range(0, g_sz, 2):
        b2_danger[g, 0, 4] = 0.78
        b2_danger[g, 1, 33] = 0.68

    b2_ten = rng.uniform(0.15, 0.80, size=(g_sz, 3)).astype(np.float64)
    # Root 2: non-discard root with extreme tenpai probs (excluded -> zero-active).
    b2_ten[2] = np.asarray([5.0e-5, 1.0 - 5.0e-5, 0.0], dtype=np.float64)

    sl_faces = np.full((g_sz, 4), -1, dtype=np.int32)
    for g in range(g_sz):
        if g in (1, 2):
            # Root 1 (all Riichi) & Root 2 (extreme b2_ten): zero-active in both 4-D & 7-D.
            continue
        if g % 4 == 0:
            # Duplicate face entry to verify deduplication parity.
            sl_faces[g] = np.asarray([4, 31, 33, 4], dtype=np.int32)
        elif g % 4 == 1:
            # Pure non-discard root (0 Ron faces, up to 3 tenpai in 7-D; zero-active in 4-D).
            continue
        elif g % 4 == 2:
            sl_faces[g] = np.asarray([0, 13, 32, 33], dtype=np.int32)
        else:
            sl_faces[g] = np.asarray([8, 18, -1, 22], dtype=np.int32)

    return lw_in, wv, phys_u32, phys_true_u32, b2_danger, b2_ten, sl_faces


__all__ = [
    "_REPO_ROOT",
    "Any",
    "Path",
    "SimpleNamespace",
    "_encode_lr_masks_u32",
    "_make_mixed_4d_7d_parity_batch",
    "_make_synthetic_batch",
    "bernoulli_deviance_trust_region_ep",
    "bfe",
    "math",
    "np",
    "pytest",
    "re",
    "rt",
    "sv8",
    "sys",
]
