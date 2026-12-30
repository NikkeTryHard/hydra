from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from hydra3_v8.compress.moment_compress import (
    _prepare_batch_phi,
    _randomized_moment_compress_batch_prepared,
)
from hydra3_v8.compress.tableau_1d import (
    _ZERO_SNAP_EPS,
    _try_cpp_rank_cube_batch,
)


def compute_compression_ess_stats(
    indices: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(ess_slot, ess_hidden)` distinguishing rollout-slot ESS from hidden-world ESS.

    Matches Deep Report #6 §14.6:
      - `ess_slot = 1 / sum_s w_s^2` (averaging power over independent continuation rollouts).
      - `ess_hidden = 1 / sum_h (sum_{s: idx[s] == h} w_s)^2` (effective distinct hidden worlds).

    Supports both 1D `[K]` (returns 0-d float64 arrays) and 2D `[G, K]` (returns `[G]` float64).
    """
    idx_arr = np.asarray(indices, dtype=np.int64)
    w_arr = np.asarray(weights, dtype=np.float64)
    if idx_arr.shape != w_arr.shape or idx_arr.ndim not in (1, 2):
        raise ValueError(
            f"indices and weights must share 1D [K] or 2D [G, K] shape, "
            f"got {idx_arr.shape} and {w_arr.shape}"
        )
    unbatched = idx_arr.ndim == 1
    if unbatched:
        idx_2d = idx_arr[None, :]
        w_2d = w_arr[None, :]
    else:
        idx_2d = idx_arr
        w_2d = w_arr

    g_sz, k_sz = int(idx_2d.shape[0]), int(idx_2d.shape[1])
    if g_sz == 0 or k_sz == 0:
        z = np.zeros((g_sz,), dtype=np.float64)
        if unbatched:
            return np.asarray(0.0, dtype=np.float64), np.asarray(0.0, dtype=np.float64)
        return z, z.copy()

    w_pos = np.where(np.isfinite(w_2d) & (w_2d > 0.0), w_2d, 0.0)
    w_sum = np.sum(w_pos, axis=1)
    has_mass = w_sum > 0.0
    wn = np.where(has_mass[:, None], w_pos / np.maximum(w_sum[:, None], 1.0e-300), 0.0)
    ess_slot = np.where(has_mass, 1.0 / np.maximum(np.sum(wn * wn, axis=1), 1.0e-300), 0.0)

    ord_i = np.argsort(idx_2d, axis=1)
    s_idx = np.take_along_axis(idx_2d, ord_i, axis=1)
    s_w = np.take_along_axis(wn, ord_i, axis=1)
    flat_g = np.repeat(np.arange(g_sz, dtype=np.intp), k_sz)
    flat_idx = s_idx.ravel()
    flat_w = s_w.ravel()
    starts = np.empty(g_sz * k_sz, dtype=bool)
    starts[0] = True
    starts[1:] = (flat_g[1:] != flat_g[:-1]) | (flat_idx[1:] != flat_idx[:-1])
    start_pos = np.flatnonzero(starts)
    grp_w = np.add.reduceat(flat_w, start_pos)
    grp_g = flat_g[start_pos]
    sum_h_sq = np.bincount(grp_g, weights=grp_w * grp_w, minlength=g_sz)
    ess_hidden = np.where(has_mass, 1.0 / np.maximum(sum_h_sq, 1.0e-300), 0.0)

    if unbatched:
        return (
            np.asarray(ess_slot[0], dtype=np.float64),
            np.asarray(ess_hidden[0], dtype=np.float64),
        )
    return ess_slot, ess_hidden


class TwoStageCompressionResult(NamedTuple):
    """Output bundle for independent two-stage (`Stage 0` + `Stage 1`) world compression."""

    idx_stage0: np.ndarray
    w_stage0: np.ndarray
    worlds_stage0: np.ndarray
    wv_stage0: np.ndarray
    idx_stage1: np.ndarray
    w_stage1: np.ndarray
    worlds_stage1: np.ndarray
    wv_stage1: np.ndarray
    ess_frac: np.ndarray
    extra_stage0: tuple[np.ndarray, ...]
    extra_stage1: tuple[np.ndarray, ...]

    @property
    def ess_slot_stage0(self) -> np.ndarray:
        """Per-root Stage-0 rollout-slot ESS `1 / sum_s w_s^2` (`[G]` float64)."""
        return compute_compression_ess_stats(self.idx_stage0, self.w_stage0)[0]

    @property
    def ess_hidden_stage0(self) -> np.ndarray:
        """Per-root Stage-0 distinct-hidden-world ESS (`[G]` float64)."""
        return compute_compression_ess_stats(self.idx_stage0, self.w_stage0)[1]

    @property
    def ess_slot_stage1(self) -> np.ndarray:
        """Per-root Stage-1 rollout-slot ESS `1 / sum_s w_s^2` (`[G]` float64)."""
        return compute_compression_ess_stats(self.idx_stage1, self.w_stage1)[0]

    @property
    def ess_hidden_stage1(self) -> np.ndarray:
        """Per-root Stage-1 distinct-hidden-world ESS (`[G]` float64)."""
        return compute_compression_ess_stats(self.idx_stage1, self.w_stage1)[1]


def compress_worlds_two_stage_np(
    worlds: np.ndarray,
    wv: np.ndarray,
    log_w: np.ndarray,
    phi: np.ndarray,
    k_stage0: int = 32,
    k_stage1: int = 32,
    seed: int = 0,
    *,
    temp: float = 1.0,
    retain_top_m: int = 0,
    tol: float = 1.0e-12,
    extra_arrays: Sequence[np.ndarray] | None = None,
    box_split: bool = True,
    rank_cap_mode: bool = False,
    phi_stage1: np.ndarray | None = None,
    stage0_only: bool = False,
    rare_mask: np.ndarray | None = None,
    prefix_k: int = 16,
    root_seeds_u64: np.ndarray | None = None,
) -> TwoStageCompressionResult:
    """Produce two independent randomized moment-preserving compressions (`Stage 0` + `Stage 1`).

    Matches Deep Report #3 §2's `192 -> 32 + 32` architecture: Stage 0 screens all `M`
    candidates on `(idx_stage0, w_stage0)` and Stage 1 evaluates surviving candidates on
    an independent moment-preserving draw `(idx_stage1, w_stage1)`, eliminating Stage-0
    winner's curse while preserving every feature moment in `phi` (and optionally a distinct
    `phi_stage1` for the 2-survivor stage) pathwise on both stages.

    When `stage0_only=True`, skips the Stage-1 compression pass and populates Stage-1 outputs
    as placeholders (copied from Stage 0 when `k_stage1 == k_stage0`, zeros otherwise); used
    by `rank_cube` + `seq_halving` where Stage 1 is immediately overwritten by survivor-pair
    recompression.

    When `rare_mask` (`[G, K_prop]` bool) is provided, applies Lean #169 lossless
    stratified-prefix slot ordering (`prefix_k` default `16`) to both stages before gathering
    `worlds`, `wv`, and `extra_arrays`, ensuring prefix/early-stop slices never starve rare
    danger worlds.

    Preserves arbitrary trailing payload shapes and dtypes on `worlds` and every array
    in `extra_arrays` (matching `infonce_systematic_resample_np`).
    """
    w_in = np.asarray(worlds)
    if w_in.ndim < 2:
        raise ValueError(f"worlds must have ndim >= 2, got shape {w_in.shape}")
    g_sz, k_prop = int(w_in.shape[0]), int(w_in.shape[1])

    wv_in = np.asarray(wv, dtype=np.uint8)
    lw_in = np.asarray(log_w, dtype=np.float64)
    phi_in = np.asarray(phi, dtype=np.float64)
    if wv_in.shape != (g_sz, k_prop):
        raise ValueError(f"wv must have shape ({g_sz}, {k_prop}), got {wv_in.shape}")
    if lw_in.shape != (g_sz, k_prop):
        raise ValueError(f"log_w must have shape ({g_sz}, {k_prop}), got {lw_in.shape}")
    if phi_in.ndim != 3 or phi_in.shape[:2] != (g_sz, k_prop):
        raise ValueError(f"phi must have shape ({g_sz}, {k_prop}, D), got {phi_in.shape}")

    p_k = int(prefix_k)
    if p_k < 1:
        raise ValueError(f"prefix_k must be >= 1, got {prefix_k}")
    rm: np.ndarray | None = None
    if rare_mask is not None:
        rm = np.asarray(rare_mask, dtype=bool)
        if rm.shape != (g_sz, k_prop):
            raise ValueError(f"rare_mask must have shape ({g_sz}, {k_prop}), got {rm.shape}")

    phi1_in: np.ndarray | None = None
    if phi_stage1 is not None:
        phi1_in = np.asarray(phi_stage1, dtype=np.float64)
        if phi1_in.ndim != 3 or phi1_in.shape[:2] != (g_sz, k_prop):
            raise ValueError(
                f"phi_stage1 must have shape ({g_sz}, {k_prop}, D), got {phi1_in.shape}"
            )

    extras: tuple[np.ndarray, ...] = ()
    if extra_arrays is not None:
        extras = tuple(np.asarray(arr) for arr in extra_arrays)
        for i, arr in enumerate(extras):
            if arr.ndim < 2 or arr.shape[:2] != (g_sz, k_prop):
                raise ValueError(
                    f"extra_arrays[{i}] must have leading shape ({g_sz}, {k_prop}), got {arr.shape}"
                )

    k0, k1 = max(1, int(k_stage0)), max(1, int(k_stage1))
    if g_sz == 0 or k_prop == 0:
        z_i0 = np.zeros((g_sz, k0), dtype=np.int32)
        z_w0 = np.zeros((g_sz, k0), dtype=np.float64)
        z_wo0 = np.zeros((g_sz, k0, *w_in.shape[2:]), dtype=w_in.dtype)
        z_wv0 = np.zeros((g_sz, k0), dtype=np.uint8)
        z_i1 = np.zeros((g_sz, k1), dtype=np.int32)
        z_w1 = np.zeros((g_sz, k1), dtype=np.float64)
        z_wo1 = np.zeros((g_sz, k1, *w_in.shape[2:]), dtype=w_in.dtype)
        z_wv1 = np.zeros((g_sz, k1), dtype=np.uint8)
        e0 = tuple(np.zeros((g_sz, k0, *a.shape[2:]), dtype=a.dtype) for a in extras)
        e1 = tuple(np.zeros((g_sz, k1, *a.shape[2:]), dtype=a.dtype) for a in extras)
        return TwoStageCompressionResult(
            idx_stage0=z_i0,
            w_stage0=z_w0,
            worlds_stage0=z_wo0,
            wv_stage0=z_wv0,
            idx_stage1=z_i1,
            w_stage1=z_w1,
            worlds_stage1=z_wo1,
            wv_stage1=z_wv1,
            ess_frac=np.zeros((g_sz,), dtype=np.float32),
            extra_stage0=e0,
            extra_stage1=e1,
        )

    valid = (wv_in > 0) & np.isfinite(lw_in)
    n_v = np.sum(valid, axis=1)
    has_valid = n_v > 0
    inv_temp = 1.0 / max(float(temp), 1.0e-6)
    with np.errstate(invalid="ignore", over="ignore"):
        scaled = np.where(valid, lw_in * inv_temp, -np.inf)
        mx_raw = np.max(scaled, axis=1, keepdims=True)
        mx = np.where(has_valid[:, None] & np.isfinite(mx_raw), mx_raw, 0.0)
        diff = np.where(valid, scaled - mx, -700.0)
        ex = np.where(valid, np.exp(np.clip(diff, -700.0, 0.0)), 0.0)
    se = np.sum(ex, axis=1, keepdims=True)
    p_soft = np.where(valid & (se > 1.0e-300), ex / np.maximum(se, 1.0e-300), 0.0)
    p_eff = np.where(
        has_valid[:, None] & (se <= 1.0e-300),
        np.where(valid, 1.0 / np.maximum(n_v[:, None], 1), 0.0),
        p_soft,
    )
    sum_p2 = np.maximum(np.sum(p_eff * p_eff, axis=1), 1.0e-300)
    ess_f = np.where(has_valid, (1.0 / sum_p2) / np.maximum(n_v, 1), 0.0).astype(np.float32)

    ss0, ss1 = np.random.SeedSequence(int(seed) & ((1 << 64) - 1)).spawn(2)
    rng0, rng1 = np.random.default_rng(ss0), np.random.default_rng(ss1)

    ret_m = int(retain_top_m)
    if ret_m < 0:
        raise ValueError(f"retain_top_m must be >= 0, got {retain_top_m}")
    # Pre-validate and prune `phi` once when shared across both stages.
    row_sums = np.sum(p_eff, axis=1)
    has_mass = row_sums > 0.0
    p_norm = np.where(has_mass[:, None], p_eff / np.maximum(row_sums[:, None], 1.0e-300), 0.0)
    n_act = np.sum(p_norm > _ZERO_SNAP_EPS, axis=1)

    rs0_u64: np.ndarray | None = None
    rs1_u64: np.ndarray | None = None
    if root_seeds_u64 is not None:
        rs0_u64 = np.ascontiguousarray(root_seeds_u64, dtype=np.uint64)
        if rs0_u64.ndim != 1 or int(rs0_u64.shape[0]) != g_sz:
            raise ValueError(f"root_seeds_u64 must have shape ({g_sz},), got {rs0_u64.shape}")
        rs1_u64 = np.ascontiguousarray(rs0_u64 ^ np.uint64(0x9E3779B97F4A7C15), dtype=np.uint64)

    cpp0 = _try_cpp_rank_cube_batch(
        p_norm,
        phi_in,
        k0,
        rng0,
        ret_m,
        tol,
        valid,
        box_split,
        rank_cap_mode,
        rm,
        p_k,
        root_seeds_u64=rs0_u64,
    )
    phi_eff0: np.ndarray | None = None
    het_cache0: dict[int, np.ndarray] | None = None
    if cpp0 is not None:
        idx0, w0 = cpp0
    elif rs0_u64 is not None:
        phi_eff0 = _prepare_batch_phi(phi_in, valid, tol)
        idx0 = np.zeros((g_sz, k0), dtype=np.int32)
        w0 = np.zeros((g_sz, k0), dtype=np.float64)
        for g in range(g_sz):
            sl_g = slice(g, g + 1)
            oi_g, ow_g = _randomized_moment_compress_batch_prepared(
                p_norm[sl_g],
                has_mass[sl_g],
                n_act[sl_g],
                phi_eff0[sl_g],
                k0,
                np.random.default_rng(int(rs0_u64[g])),
                ret_m,
                tol,
                valid[sl_g],
                box_split,
                rank_cap_mode=rank_cap_mode,
                rare_mask=None if rm is None else rm[sl_g],
                prefix_k=p_k,
            )
            idx0[g] = oi_g[0]
            w0[g] = ow_g[0]
    else:
        phi_eff0 = _prepare_batch_phi(phi_in, valid, tol)
        het_cache0 = None if (stage0_only or phi1_in is not None) else {}
        idx0, w0 = _randomized_moment_compress_batch_prepared(
            p_norm,
            has_mass,
            n_act,
            phi_eff0,
            k0,
            rng0,
            ret_m,
            tol,
            valid,
            box_split,
            rank_cap_mode=rank_cap_mode,
            het_cache=het_cache0,
            rare_mask=rm,
            prefix_k=p_k,
        )
    g_ar = np.arange(g_sz, dtype=np.intp)[:, None]
    w_s0 = w_in[g_ar, idx0]
    wv_s0 = np.where(has_valid[:, None], wv_in[g_ar, idx0], np.uint8(0)).astype(np.uint8)
    extra_s0 = tuple(a[g_ar, idx0] for a in extras)
    if not bool(np.all(has_valid)):
        empty_g = np.flatnonzero(~has_valid)
        w_s0[empty_g] = 0
        for a0 in extra_s0:
            a0[empty_g] = 0

    if stage0_only:
        if k1 == k0:
            idx1 = idx0.copy()
            w1 = w0.copy()
            w_s1 = w_s0.copy()
            wv_s1 = wv_s0.copy()
            extra_s1 = tuple(a0.copy() for a0 in extra_s0)
        else:
            idx1 = np.zeros((g_sz, k1), dtype=np.int32)
            w1 = np.zeros((g_sz, k1), dtype=np.float64)
            w_s1 = np.zeros((g_sz, k1, *w_in.shape[2:]), dtype=w_in.dtype)
            wv_s1 = np.zeros((g_sz, k1), dtype=np.uint8)
            extra_s1 = tuple(np.zeros((g_sz, k1, *a.shape[2:]), dtype=a.dtype) for a in extras)
    else:
        phi1_src = phi1_in if phi1_in is not None else phi_in
        cpp1 = _try_cpp_rank_cube_batch(
            p_norm,
            phi1_src,
            k1,
            rng1,
            ret_m,
            tol,
            valid,
            box_split,
            rank_cap_mode,
            rm,
            p_k,
            root_seeds_u64=rs1_u64,
        )
        if cpp1 is not None:
            idx1, w1 = cpp1
        elif rs1_u64 is not None:
            if phi1_in is not None:
                phi_eff1 = _prepare_batch_phi(phi1_in, valid, tol)
            else:
                if phi_eff0 is None:
                    phi_eff0 = _prepare_batch_phi(phi_in, valid, tol)
                phi_eff1 = phi_eff0
            idx1 = np.zeros((g_sz, k1), dtype=np.int32)
            w1 = np.zeros((g_sz, k1), dtype=np.float64)
            for g in range(g_sz):
                sl_g = slice(g, g + 1)
                oi_g, ow_g = _randomized_moment_compress_batch_prepared(
                    p_norm[sl_g],
                    has_mass[sl_g],
                    n_act[sl_g],
                    phi_eff1[sl_g],
                    k1,
                    np.random.default_rng(int(rs1_u64[g])),
                    ret_m,
                    tol,
                    valid[sl_g],
                    box_split,
                    rank_cap_mode=rank_cap_mode,
                    rare_mask=None if rm is None else rm[sl_g],
                    prefix_k=p_k,
                )
                idx1[g] = oi_g[0]
                w1[g] = ow_g[0]
        else:
            if phi1_in is not None:
                phi_eff1 = _prepare_batch_phi(phi1_in, valid, tol)
                het_cache1: dict[int, np.ndarray] | None = None
            else:
                if phi_eff0 is None:
                    phi_eff0 = _prepare_batch_phi(phi_in, valid, tol)
                phi_eff1 = phi_eff0
                het_cache1 = het_cache0
            idx1, w1 = _randomized_moment_compress_batch_prepared(
                p_norm,
                has_mass,
                n_act,
                phi_eff1,
                k1,
                rng1,
                ret_m,
                tol,
                valid,
                box_split,
                rank_cap_mode=rank_cap_mode,
                het_cache=het_cache1,
                rare_mask=rm,
                prefix_k=p_k,
            )
        w_s1 = w_in[g_ar, idx1]
        wv_s1 = np.where(has_valid[:, None], wv_in[g_ar, idx1], np.uint8(0)).astype(np.uint8)
        extra_s1 = tuple(a[g_ar, idx1] for a in extras)
        if not bool(np.all(has_valid)):
            empty_g = np.flatnonzero(~has_valid)
            w_s1[empty_g] = 0
            for a1 in extra_s1:
                a1[empty_g] = 0

    return TwoStageCompressionResult(
        idx_stage0=idx0,
        w_stage0=w0,
        worlds_stage0=w_s0,
        wv_stage0=wv_s0,
        idx_stage1=idx1,
        w_stage1=w1,
        worlds_stage1=w_s1,
        wv_stage1=wv_s1,
        ess_frac=ess_f,
        extra_stage0=extra_s0,
        extra_stage1=extra_s1,
    )
