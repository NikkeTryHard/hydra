"""Host-side numeric primitives (BF16 conversion, softmax ESS, InfoNCE resampling)."""

from __future__ import annotations

import numpy as np


def _tok_to_f32_np(tok: np.ndarray) -> np.ndarray:
    """Decode uint16-bitcast BF16 (or float) public tokens to float32 on host."""
    arr = np.asarray(tok)
    if arr.dtype == np.uint16:
        return (arr.astype(np.uint32) << 16).view(np.float32)
    return arr.astype(np.float32)


def _f32_to_bf16_u16_np(tok: np.ndarray) -> np.ndarray:
    """Encode public token tensor `[N, 39, >=128]` into uint16-bitcast BF16 `[N, 39, 128]`."""
    arr = np.asarray(tok)
    if arr.dtype == np.uint16:
        return np.ascontiguousarray(arr[:, :, :128], dtype=np.uint16)
    f32 = np.ascontiguousarray(arr[:, :, :128], dtype=np.float32)
    u32 = f32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return np.ascontiguousarray(((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16))


def _softmax_and_ess_f64(s_v: np.ndarray, t_val: float) -> tuple[np.ndarray, float]:
    """Compute float64 masked softmax probabilities and Kish-ESS fraction for 1 root."""
    inv_tv = 1.0 / max(float(t_val), 1.0e-6)
    sc_t = s_v * inv_tv
    mx_t = float(np.max(sc_t))
    ex_t = np.exp(np.maximum(sc_t - mx_t, -80.0))
    se_t = float(np.sum(ex_t))
    if se_t <= 1.0e-30:
        p_v = np.full(s_v.shape, 1.0 / float(s_v.size), dtype=np.float64)
    else:
        p_v = ex_t / se_t
    sum_p2_t = float(np.sum(p_v * p_v))
    ess_r_t = (1.0 / max(sum_p2_t, 1.0e-30)) / float(s_v.size)
    return p_v, ess_r_t


def _infonce_systematic_resample_np(
    worlds_4x37: np.ndarray,
    world_valid: np.ndarray,
    scores: np.ndarray,
    k_out: int,
    temp: float,
    seed: int,
    *,
    unique_pps: bool = False,
    min_ess_frac: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rescore proposal worlds via masked softmax(scores / temp) and deterministic resampling.

    When `unique_pps=False` and `min_ess_frac <= 0.0`, performs bit-exact with-replacement
    systematic resampling returning uniform zero `ll_out`. When `unique_pps=True`, applies
    optional Kish-ESS tempering followed by Certainty-Set + Systematic-PPS without-replacement
    Horvitz-Thompson selection, returning strictly distinct worlds and `log(max(w_j, 1e-12))`
    importance weights in `ll_out`.

    Returns `(worlds_out [G, k_out, 4, 37] uint8, wv_out [G, k_out] uint8,
    ll_out [G, k_out] float32, ess_frac [G] float32)`.
    """
    w_in = np.asarray(worlds_4x37, dtype=np.uint8)
    wv_in = np.asarray(world_valid, dtype=np.uint8)
    sc_in = np.asarray(scores, dtype=np.float32)
    g_sz, k_prop = int(w_in.shape[0]), int(w_in.shape[1])
    k_o = max(1, int(k_out))
    w_out = np.zeros((g_sz, k_o, 4, 37), dtype=np.uint8)
    wv_out = np.zeros((g_sz, k_o), dtype=np.uint8)
    ll_out = np.zeros((g_sz, k_o), dtype=np.float32)
    ess_frac = np.zeros((g_sz,), dtype=np.float32)
    if g_sz == 0 or k_prop <= 0:
        return w_out, wv_out, ll_out, ess_frac

    min_ess_f = max(0.0, float(min_ess_frac))
    if (not unique_pps) and (min_ess_f <= 0.0):
        inv_t = np.float32(1.0 / max(float(temp), 1.0e-6))
        valid = (wv_in > 0) & np.isfinite(sc_in)
        n_valid = np.sum(valid, axis=-1)
        scaled = np.where(valid, sc_in * inv_t, np.float32(-1.0e30))
        mx = np.max(scaled, axis=-1, keepdims=True)
        ex = np.where(valid, np.exp(np.maximum(scaled - mx, np.float32(-80.0))), np.float32(0.0))
        se = np.sum(ex, axis=-1, keepdims=True)
        p_w = np.where(
            valid & (se > np.float32(1.0e-30)),
            ex / np.maximum(se, np.float32(1.0e-30)),
            np.float32(0.0),
        )
        sum_p2 = np.sum(p_w * p_w, axis=-1)
        ess = np.where(
            (n_valid > 0) & (sum_p2 > np.float32(1.0e-30)),
            np.float32(1.0) / np.maximum(sum_p2, np.float32(1.0e-30)),
            np.float32(0.0),
        )
        ess_frac = np.where(
            n_valid > 0, ess / np.maximum(n_valid.astype(np.float32), 1.0), 0.0
        ).astype(np.float32)

        u_grid = np.arange(k_o, dtype=np.float64) / float(k_o)
        seed_u64 = int(seed) & ((1 << 64) - 1)
        for g in range(g_sz):
            if int(n_valid[g]) <= 0:
                take = min(k_o, k_prop)
                w_out[g, :take] = w_in[g, :take]
                continue
            # Deterministic SplitMix64 uniform offset u0 in [0, 1 / k_out).
            z = (seed_u64 + ((g + 1) * 0x9E3779B97F4A7C15)) & ((1 << 64) - 1)
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
            z = z ^ (z >> 31)
            u0 = (float(z >> 11) * (1.0 / float(1 << 53))) / float(k_o)
            u_pts = u0 + u_grid
            valid_idx = np.flatnonzero(valid[g])
            last_v = int(valid_idx[-1])
            cdf = np.cumsum(p_w[g].astype(np.float64))
            cdf[last_v:] = 1.0
            sel = np.clip(np.searchsorted(cdf, u_pts, side="right"), 0, last_v)
            w_out[g] = w_in[g, sel]
            wv_out[g] = 1
        return w_out, wv_out, ll_out, ess_frac

    valid = (wv_in > 0) & np.isfinite(sc_in)
    t_base = max(float(temp), 1.0e-3) if min_ess_f > 0.0 else max(float(temp), 1.0e-6)
    seed_u64 = int(seed) & ((1 << 64) - 1)
    for g in range(g_sz):
        valid_idx = np.flatnonzero(valid[g])
        n_v = int(valid_idx.size)
        if n_v <= 0:
            take = min(k_o, k_prop)
            w_out[g, :take] = w_in[g, :take]
            continue

        s_v = sc_in[g, valid_idx].astype(np.float64)
        p_v, ess_r = _softmax_and_ess_f64(s_v, t_base)
        if min_ess_f > 0.0 and n_v > 1 and ess_r < min_ess_f:
            lo = t_base
            hi = max(t_base * 64.0, 64.0)
            while hi < 1.0e4 and _softmax_and_ess_f64(s_v, hi)[1] < min_ess_f:
                lo = hi
                hi = min(hi * 2.0, 1.0e4)
            for _ in range(10):
                mid = 0.5 * (lo + hi)
                _, ess_mid = _softmax_and_ess_f64(s_v, mid)
                if ess_mid >= min_ess_f:
                    hi = mid
                else:
                    lo = mid
            p_v, ess_r = _softmax_and_ess_f64(s_v, hi)
        ess_frac[g] = np.float32(ess_r)

        # Deterministic SplitMix64 uniform u_unit in [0, 1).
        z = (seed_u64 + ((g + 1) * 0x9E3779B97F4A7C15)) & ((1 << 64) - 1)
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
        z = z ^ (z >> 31)
        u_unit = float(z >> 11) * (1.0 / float(1 << 53))

        if not unique_pps:
            u_pts = (u_unit / float(k_o)) + (np.arange(k_o, dtype=np.float64) / float(k_o))
            cdf = np.cumsum(p_v)
            cdf[-1] = 1.0
            sel_pos = np.clip(np.searchsorted(cdf, u_pts, side="right"), 0, n_v - 1)
            w_out[g] = w_in[g, valid_idx[sel_pos]]
            wv_out[g] = 1
            continue

        if n_v <= k_o:
            w_out[g, :n_v] = w_in[g, valid_idx]
            wv_out[g, :n_v] = 1
            ll_out[g, :n_v] = np.log(np.maximum(p_v, 1.0e-12)).astype(np.float32)
            if n_v < k_o:
                # Pad deficit slots with valid tiles for C++ safety and mark invalid (weight 0).
                w_out[g, n_v:] = w_in[g, valid_idx[0]]
                wv_out[g, n_v:] = 0
                ll_out[g, n_v:] = np.float32(np.log(1.0e-12))
            continue

        in_s = np.ones(n_v, dtype=np.bool_)
        cert_locs: list[int] = []
        k_rem = k_o
        while k_rem > 0:
            s_idx = np.flatnonzero(in_s)
            if int(s_idx.size) <= k_rem:
                cert_locs.extend(int(x) for x in s_idx)
                in_s[s_idx] = False
                k_rem -= int(s_idx.size)
                break
            p_s = p_v[s_idx]
            sum_s = float(np.sum(p_s))
            if sum_s <= 1.0e-30:
                break
            heavy = (p_s * float(k_rem)) >= (sum_s * (1.0 - 1.0e-12))
            if not bool(np.any(heavy)):
                break
            heavy_locs = s_idx[heavy]
            if int(heavy_locs.size) > k_rem:
                order_h = np.argsort(-p_v[heavy_locs], kind="stable")[:k_rem]
                heavy_locs = heavy_locs[order_h]
            in_s[heavy_locs] = False
            cert_locs.extend(int(x) for x in heavy_locs)
            k_rem -= int(heavy_locs.size)

        sel_locs = np.empty((k_o,), dtype=np.int64)
        ht_weights = np.empty((k_o,), dtype=np.float64)
        n_cert = len(cert_locs)
        if n_cert > 0:
            cert_arr = np.asarray(cert_locs, dtype=np.int64)
            cert_sorted = cert_arr[np.argsort(-p_v[cert_arr], kind="stable")]
            sel_locs[:n_cert] = cert_sorted
            ht_weights[:n_cert] = p_v[cert_sorted]

        if k_rem > 0:
            s_idx = np.flatnonzero(in_s)
            p_s = p_v[s_idx]
            sum_s = float(np.sum(p_s))
            if sum_s > 1.0e-30:
                pi_s = (float(k_rem) / sum_s) * p_s
                ht_w_s = sum_s / float(k_rem)
            else:
                pi_s = np.full(s_idx.shape, float(k_rem) / float(s_idx.size), dtype=np.float64)
                ht_w_s = 1.0e-12
            cdf_pi = np.cumsum(pi_s)
            cdf_pi[-1] = float(k_rem)
            u_pts = u_unit + np.arange(k_rem, dtype=np.float64)
            sel_pos = np.clip(np.searchsorted(cdf_pi, u_pts, side="right"), 0, int(s_idx.size) - 1)
            sel_locs[n_cert:] = s_idx[sel_pos]
            ht_weights[n_cert:] = ht_w_s

        w_out[g] = w_in[g, valid_idx[sel_locs]]
        wv_out[g] = 1
        ll_out[g] = np.log(np.maximum(ht_weights, 1.0e-12)).astype(np.float32)
    return w_out, wv_out, ll_out, ess_frac


def _f32_to_bf16_u16_any_np(arr: np.ndarray) -> np.ndarray:
    """Convert any float/uint16 array into contiguous uint16-bitcast BF16."""
    src = np.asarray(arr)
    if src.dtype == np.uint16:
        return np.ascontiguousarray(src, dtype=np.uint16)
    f32 = np.ascontiguousarray(src, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return np.ascontiguousarray(((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16))
