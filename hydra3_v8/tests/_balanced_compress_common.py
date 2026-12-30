"""Unit tests and latency benchmarks for `hydra3_v8.balanced_compress`."""

from __future__ import annotations

import importlib
import math
import sys
import time
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

np = importlib.import_module("numpy")
pytest = importlib.import_module("pytest")
_mod = importlib.import_module("hydra3_v8.balanced_compress")
_apply_stratified_slot_order_1d = _mod._apply_stratified_slot_order_1d
_apply_stratified_slot_order_batch = _mod._apply_stratified_slot_order_batch
_batch_box_flight_np = _mod._batch_box_flight_np
_batch_reduce_groups_np = _mod._batch_reduce_groups_np
_box_flight_tableau_window_1d = _mod._box_flight_tableau_window_1d
_compress_batch_box_split_hetero_band = _mod._compress_batch_box_split_hetero_band
_compress_batch_box_split_same_r = _mod._compress_batch_box_split_same_r
_compress_batch_tree_fast = _mod._compress_batch_tree_fast
_extract_independent_rows = _mod._extract_independent_rows
_prune_globally_collinear_cols = _mod._prune_globally_collinear_cols
_soft_placement_utility_np = _mod._soft_placement_utility_np
build_action_diff_compression_features_np = _mod.build_action_diff_compression_features_np
build_mahjong_compression_features_np = _mod.build_mahjong_compression_features_np
compress_worlds_two_stage_np = _mod.compress_worlds_two_stage_np
compute_compression_ess_stats = _mod.compute_compression_ess_stats
compute_per_action_settlement_control_np = _mod.compute_per_action_settlement_control_np
order_slots_stratified_prefix_np = _mod.order_slots_stratified_prefix_np
randomized_moment_compress_1d = _mod.randomized_moment_compress_1d
randomized_moment_compress_batch = _mod.randomized_moment_compress_batch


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


def _pack_w3_mean_bp(mean_bp: int) -> np.uint32:
    bp10 = min(max(int(mean_bp), 0) // 10, 0x3FF)
    tier = 0 if mean_bp <= 0 else (1 if mean_bp < 800 else (2 if mean_bp < 2000 else 3))
    return np.uint32(tier | (tier << 2) | (bp10 << 4) | (bp10 << 14) | (1 << 24))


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


__all__ = [
    "_REPO_ROOT",
    "Path",
    "_apply_stratified_slot_order_1d",
    "_apply_stratified_slot_order_batch",
    "_assert_compression_invariants",
    "_batch_box_flight_np",
    "_batch_reduce_groups_np",
    "_box_flight_tableau_window_1d",
    "_compress_batch_box_split_hetero_band",
    "_compress_batch_box_split_same_r",
    "_compress_batch_tree_fast",
    "_extract_independent_rows",
    "_f32_to_bf16_u16",
    "_make_wave148f_mahjong_fixture",
    "_pack_w3_mean_bp",
    "_prune_globally_collinear_cols",
    "_sharp_weights",
    "_shifted_vdc_indices",
    "_skewed_infonce_p_with_heavy_world",
    "_soft_placement_utility_np",
    "build_action_diff_compression_features_np",
    "build_mahjong_compression_features_np",
    "compress_worlds_two_stage_np",
    "compute_compression_ess_stats",
    "compute_per_action_settlement_control_np",
    "math",
    "np",
    "order_slots_stratified_prefix_np",
    "pytest",
    "randomized_moment_compress_1d",
    "randomized_moment_compress_batch",
    "sys",
    "time",
]
