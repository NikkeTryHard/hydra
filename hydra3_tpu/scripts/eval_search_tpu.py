"""Design-C 2-Stage Mega-Batched TPU Search Evaluator CLI (Phase 4C / P1-25).

Evaluates Hydra3 v7.2 Hero across `--search-mode {0ply,stage1_privq,design_c_2stage}`
against Mortal-0308 (FP32), Epsilon-Prism v760 (TF32), Hydra 7.1.1 (BF16), or Hydra 7.2
(BF16) natively on TPU v6e-1 while recording all mandatory P1-25 search telemetry fields:
`riichi_invalid_worlds`, `agari_cert_applied`, `bayes_ess_ratio`, `jensen_gap`,
`hard_turn_rate`, `tier1_resolve_rate`, and `search_override_rate`.
"""

from __future__ import annotations

import argparse
import functools
import math
import os
import subprocess
import sys
import time
from collections import deque
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Literal, NamedTuple, Protocol, runtime_checkable

import numpy as np

SearchMode = Literal["0ply", "stage1_privq", "design_c_2stage", "path_b"]
_ORPHAN_FACES: tuple[int, ...] = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)
_ORPHAN_BITS: int = sum(1 << f for f in _ORPHAN_FACES)
_GENBUTSU_COLS: tuple[int, ...] = (28, 34, 40, 96, 97, 98)
_BIT_POWERS_34: np.ndarray = np.uint64(1) << np.arange(34, dtype=np.uint64)
_DESC_COL_KIND: int = 1
_DESC_COL_PRIMARY_FACE: int = 3
_DESC_COL_DECLARE_RIICHI: int = 6
_KIND_DISCARD: int = 1
_KIND_TSUMOGIRI: int = 2
_KIND_RIICHI_DISCARD: int = 3
_TOK_MATCH_COL_LIVE_WALL: int = 15
_EQ_BUCKETS: tuple[int, ...] = (64, 128, 256, 512)
_INFONCE_G_BUCKETS: tuple[int, ...] = (16, 32, 64, 128)
_DEFAULT_SEARCH_POOL_MAX_THREADS: int = 16
_DEFENSIVE_WORLD_TEMP: float = 1.35
_DEFENSIVE_WAIT_TEMP: float = 1.15
_FURITEN_RIICHI_LL_PENALTY: float = -2.5


def _b1_sinkhorn_probs(b1_logits: Any, tok_bf16: Any) -> Any:
    """Project B1 `[B, 4, 37]` logits onto exact `(zone_sz, unseen_37)` marginals via Sinkhorn.

    Extracts exact public unseen tile counts and opponent hand sizes from public wire columns
    matching C++ `collect_public_unseen`:
    - `tok[:, :34, 5] * 4`: unseen face counts `4 - seen[f]`
    - `tok[:, (4, 13, 22), 1]` / `col 6`: hero-held / publicly-visible red-five indicators
    - `tok[:, 35:38, 32] * 4`: opponent meld counts (`zone_sz[o] = max(0, 13 - 3 * melds)`)
    Returns `b1_sinkhorn(b1_logits, row_sums, col_sums) / col_sums` (falling back to softmax
    along axis `-2` on zero-unseen tiles or degenerate padded rows).
    """
    import jax
    import jax.numpy as jnp
    from hydra3_tpu.model import b1_sinkhorn
    from jax import lax

    lg = b1_logits.astype(jnp.float32)
    tok_f = (
        lax.bitcast_convert_type(tok_bf16, jnp.bfloat16).astype(jnp.float32)
        if tok_bf16.dtype == jnp.uint16
        else tok_bf16.astype(jnp.float32)
    )
    face_unseen = jnp.clip(jnp.round(tok_f[:, :34, 5] * jnp.float32(4.0)), 0.0, 4.0)
    red_idx = jnp.asarray((4, 13, 22), dtype=jnp.int32)
    red_seen = (tok_f[:, red_idx, 1] > 0.5) | (tok_f[:, red_idx, 6] > 0.5)
    red_unseen = jnp.where(
        red_seen,
        jnp.float32(0.0),
        jnp.minimum(face_unseen[:, red_idx], jnp.float32(1.0)),
    )
    col_34 = face_unseen.at[:, red_idx].set(face_unseen[:, red_idx] - red_unseen)
    col_sums = jnp.concatenate([col_34, red_unseen], axis=-1)

    opp_melds = jnp.clip(jnp.round(tok_f[:, 35:38, 32] * jnp.float32(4.0)), 0.0, 4.0)
    opp_sz = jnp.maximum(jnp.float32(0.0), jnp.float32(13.0) - jnp.float32(3.0) * opp_melds)
    tot_u = jnp.sum(col_sums, axis=-1)
    opp_sum = jnp.sum(opp_sz, axis=-1)
    wall_sz = jnp.maximum(jnp.float32(0.0), tot_u - opp_sum)
    row_sums = jnp.concatenate([opp_sz, wall_sz[:, None]], axis=-1)

    p_cnt = b1_sinkhorn(lg, row_sums, col_sums)
    sm = jax.nn.softmax(lg, axis=-2)
    valid_sh = (tot_u > 0.0) & (tot_u >= opp_sum - jnp.float32(1.0e-3))
    col_pos = col_sums > 0.0
    p_norm = p_cnt / jnp.maximum(col_sums[:, None, :], jnp.float32(1.0e-12))
    return jnp.where(valid_sh[:, None, None] & col_pos[:, None, :], p_norm, sm)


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


class OpdShardWriter:
    """Atomic S3/S4 Buffer-OPD `.npz` shard producer for Stage-2 searched roots."""

    SHARD_KEYS: tuple[str, ...] = (
        "tok_pub_u16",
        "events_u32",
        "event_lens",
        "desc_bk",
        "legal_counts",
        "sigma_star",
        "q_completed",
        "old_logits",
        "override_mask",
        "dq_gain",
        "gamma_purif",
        "delta_jensen",
    )
    V73_EXTRA_KEYS: tuple[str, ...] = ("tok_ext_u16", "cand_feat_u16")

    def __init__(
        self,
        out_dir: str | Path,
        shard_size: int = 8192,
        *,
        wire_version: int = 6,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.shard_size = max(1, int(shard_size))
        self.wire_version = int(wire_version)
        if self.wire_version not in (6, 7):
            raise ValueError(f"OpdShardWriter wire_version must be 6 or 7, got {self.wire_version}")
        self.max_events = 96 if self.wire_version >= 7 else 72
        self.shard_keys: tuple[str, ...] = (
            self.SHARD_KEYS + self.V73_EXTRA_KEYS if self.wire_version >= 7 else self.SHARD_KEYS
        )
        self._buf: dict[str, list[np.ndarray]] = {k: [] for k in self.shard_keys}
        self._buffered: int = 0
        self.shards_written: int = 0
        self.total_written: int = 0

    def append(
        self,
        *,
        tok_pub_128: np.ndarray,
        events_u32: np.ndarray,
        event_lens: np.ndarray,
        desc_bk: np.ndarray,
        legal_counts: np.ndarray,
        sigma_star: np.ndarray,
        q_completed: np.ndarray,
        old_logits: np.ndarray,
        override_mask: np.ndarray,
        dq_gain: np.ndarray,
        gamma_purif: np.ndarray,
        delta_jensen: np.ndarray,
        tok_ext_u16: np.ndarray | None = None,
        cand_feat_u16: np.ndarray | None = None,
    ) -> None:
        n_rows = int(np.asarray(legal_counts).shape[0])
        if n_rows <= 0:
            return
        ev_arr = np.ascontiguousarray(events_u32, dtype=np.uint32)
        if ev_arr.ndim != 2 or ev_arr.shape[1] != self.max_events:
            raise ValueError(
                f"OpdShardWriter(wire_version={self.wire_version}) expected events_u32 "
                f"shape (N, {self.max_events}), got {ev_arr.shape}"
            )
        row_map: dict[str, np.ndarray] = {
            "tok_pub_u16": _f32_to_bf16_u16_np(tok_pub_128),
            "events_u32": ev_arr,
            "event_lens": np.ascontiguousarray(event_lens, dtype=np.int32),
            "desc_bk": np.ascontiguousarray(desc_bk, dtype=np.int8),
            "legal_counts": np.ascontiguousarray(legal_counts, dtype=np.int32),
            "sigma_star": np.ascontiguousarray(sigma_star, dtype=np.float32),
            "q_completed": np.ascontiguousarray(q_completed, dtype=np.float32),
            "old_logits": np.ascontiguousarray(old_logits, dtype=np.float32),
            "override_mask": np.ascontiguousarray(override_mask, dtype=np.bool_),
            "dq_gain": np.ascontiguousarray(dq_gain, dtype=np.float32),
            "gamma_purif": np.ascontiguousarray(gamma_purif, dtype=np.float32),
            "delta_jensen": np.ascontiguousarray(delta_jensen, dtype=np.float32),
        }
        if self.wire_version >= 7:
            if tok_ext_u16 is None or cand_feat_u16 is None:
                raise ValueError(
                    "OpdShardWriter(wire_version=7) requires tok_ext_u16 and cand_feat_u16"
                )
            row_map["tok_ext_u16"] = _f32_to_bf16_u16_any_np(tok_ext_u16)
            row_map["cand_feat_u16"] = _f32_to_bf16_u16_any_np(cand_feat_u16)
        for k, arr in row_map.items():
            self._buf[k].append(arr)
        self._buffered += n_rows
        while self._buffered >= self.shard_size:
            self._flush_n(self.shard_size)

    def _flush_n(self, n_rows: int) -> None:
        if n_rows <= 0 or self._buffered <= 0:
            return
        n_take = min(int(n_rows), self._buffered)
        merged: dict[str, np.ndarray] = {
            k: (v[0] if len(v) == 1 else np.concatenate(v, axis=0)) for k, v in self._buf.items()
        }
        payload = {k: np.ascontiguousarray(arr[:n_take]) for k, arr in merged.items()}
        rem = self._buffered - n_take
        if rem > 0:
            self._buf = {k: [np.ascontiguousarray(arr[n_take:])] for k, arr in merged.items()}
        else:
            self._buf = {k: [] for k in self.shard_keys}
        self._buffered = rem

        self.out_dir.mkdir(parents=True, exist_ok=True)
        final_path = self.out_dir / f"shard_{self.shards_written:04d}.npz"
        tmp_path = self.out_dir / f".shard_{self.shards_written:04d}.tmp.{os.getpid()}.npz"
        with open(tmp_path, "wb") as fh:
            np.savez(fh, **payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, final_path)
        self.shards_written += 1
        self.total_written += n_take

    def flush(self) -> None:
        if self._buffered > 0:
            self._flush_n(self._buffered)


def _extract_genbutsu_np(tok_pub_128: np.ndarray) -> np.ndarray:
    """Extract strictly public `[B, 3, 34]` bool genbutsu mask from v7.2 public tokens."""
    arr = np.asarray(tok_pub_128)
    sel = _tok_to_f32_np(arr[:, 0:34, _GENBUTSU_COLS])
    hi = sel > 0.5
    return np.swapaxes(hi[:, :, 0:3] | hi[:, :, 3:6], 1, 2)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(np.asarray(x, dtype=np.float32), -40.0, 40.0)
    return (1.0 / (1.0 + np.exp(-xc))).astype(np.float32)


@functools.lru_cache(maxsize=65536)
def _suit_can_all_melds_9(counts: tuple[int, ...]) -> bool:
    for i, ci in enumerate(counts):
        if ci == 0:
            continue
        if ci >= 3:
            nxt = counts[:i] + (ci - 3,) + counts[i + 1 :]
            if _suit_can_all_melds_9(nxt):
                return True
        if i <= 6 and counts[i + 1] > 0 and counts[i + 2] > 0:
            nxt = counts[:i] + (ci - 1, counts[i + 1] - 1, counts[i + 2] - 1) + counts[i + 3 :]
            if _suit_can_all_melds_9(nxt):
                return True
        return False
    return True


@functools.lru_cache(maxsize=65536)
def _suit_can_meld_9(counts: tuple[int, ...]) -> tuple[bool, bool]:
    rem = sum(counts) % 3
    if rem == 1:
        return False, False
    if rem == 0:
        return _suit_can_all_melds_9(counts), False
    for i, ci in enumerate(counts):
        if ci >= 2:
            nxt = counts[:i] + (ci - 2,) + counts[i + 1 :]
            if _suit_can_all_melds_9(nxt):
                return False, True
    return False, False


@functools.lru_cache(maxsize=65536)
def _suit_wait_mask_pair(counts: tuple[int, ...]) -> int:
    """9-bit wait mask for a suit with `sum % 3 == 1` to complete melds + 1 pair."""
    mask = 0
    for i in range(9):
        ci = counts[i]
        if ci >= 4:
            continue
        lo = 0 if i < 2 else i - 2
        hi = 8 if i > 6 else i + 2
        if not any(counts[j] > 0 for j in range(lo, hi + 1)):
            continue
        if _suit_can_meld_9(counts[:i] + (ci + 1,) + counts[i + 1 :])[1]:
            mask |= 1 << i
    return mask


@functools.lru_cache(maxsize=65536)
def _suit_wait_mask_meld(counts: tuple[int, ...]) -> int:
    """9-bit wait mask for a suit with `sum % 3 == 2` to complete all melds (0 pairs)."""
    mask = 0
    for i in range(9):
        ci = counts[i]
        if ci >= 4:
            continue
        lo = 0 if i < 2 else i - 2
        hi = 8 if i > 6 else i + 2
        if not any(counts[j] > 0 for j in range(lo, hi + 1)):
            continue
        if _suit_can_all_melds_9(counts[:i] + (ci + 1,) + counts[i + 1 :]):
            mask |= 1 << i
    return mask


@functools.lru_cache(maxsize=8192)
def _honors_status_7(counts: tuple[int, ...]) -> tuple[bool, bool]:
    """Return `(all_triplets, triplets_plus_pair)` for 7 honor counts."""
    pairs = 0
    for cf in counts:
        if cf == 2:
            pairs += 1
        elif cf not in (0, 3):
            return False, False
    return pairs == 0, pairs == 1


@functools.lru_cache(maxsize=8192)
def _honors_wait_mask_pair(counts: tuple[int, ...]) -> int:
    """7-bit wait mask for honors with `sum % 3 == 1` to complete triplets + 1 pair."""
    mask = 0
    for i in range(7):
        ci = counts[i]
        if ci == 0 or ci >= 4:
            continue
        if _honors_status_7(counts[:i] + (ci + 1,) + counts[i + 1 :])[1]:
            mask |= 1 << i
    return mask


@functools.lru_cache(maxsize=8192)
def _honors_wait_mask_meld(counts: tuple[int, ...]) -> int:
    """7-bit wait mask for honors with `sum % 3 == 2` to complete all triplets."""
    mask = 0
    for i in range(7):
        ci = counts[i]
        if ci == 0 or ci >= 4:
            continue
        if _honors_status_7(counts[:i] + (ci + 1,) + counts[i + 1 :])[0]:
            mask |= 1 << i
    return mask


def _hand_wait_mask_34(hand37: np.ndarray) -> int:
    """Exact 34-bit formal tenpai wait mask for a 37-face concealed hand (karaten-excluded)."""
    c = [int(hand37[f]) for f in range(34)]
    c[4] += int(hand37[34])
    c[13] += int(hand37[35])
    c[22] += int(hand37[36])
    g0 = tuple(c[0:9])
    g1 = tuple(c[9:18])
    g2 = tuple(c[18:27])
    g3 = tuple(c[27:34])
    s0, s1, s2, s3 = sum(g0), sum(g1), sum(g2), sum(g3)
    tot = s0 + s1 + s2 + s3
    if tot not in (1, 4, 7, 10, 13):
        return 0
    rems = (s0 % 3, s1 % 3, s2 % 3, s3 % 3)
    groups = (g0, g1, g2, g3)
    shifts = (0, 9, 18, 27)
    n1 = sum(1 for r in rems if r == 1)
    n2 = sum(1 for r in rems if r == 2)
    wmask = 0

    if n1 == 1 and n2 == 0:
        idx = rems.index(1)
        ok_others = True
        for gi in range(4):
            if gi == idx:
                continue
            if gi < 3:
                if not _suit_can_all_melds_9(groups[gi]):
                    ok_others = False
                    break
            elif not _honors_status_7(groups[3])[0]:
                ok_others = False
                break
        if ok_others:
            if idx < 3:
                wmask |= _suit_wait_mask_pair(groups[idx]) << shifts[idx]
            else:
                wmask |= _honors_wait_mask_pair(groups[3]) << 27
    elif n1 == 0 and n2 == 2:
        a = rems.index(2)
        b = rems.index(2, a + 1)
        ok_zeros = True
        for gi in range(4):
            if gi in (a, b):
                continue
            if gi < 3:
                if not _suit_can_all_melds_9(groups[gi]):
                    ok_zeros = False
                    break
            elif not _honors_status_7(groups[3])[0]:
                ok_zeros = False
                break
        if ok_zeros:
            pair_a = _suit_can_meld_9(groups[a])[1] if a < 3 else _honors_status_7(groups[3])[1]
            pair_b = _suit_can_meld_9(groups[b])[1] if b < 3 else _honors_status_7(groups[3])[1]
            if pair_a:
                wmask |= (
                    (_suit_wait_mask_meld(groups[b]) << shifts[b])
                    if b < 3
                    else (_honors_wait_mask_meld(groups[3]) << 27)
                )
            if pair_b:
                wmask |= (
                    (_suit_wait_mask_meld(groups[a]) << shifts[a])
                    if a < 3
                    else (_honors_wait_mask_meld(groups[3]) << 27)
                )

    if tot == 13:
        pairs = 0
        singles = 0
        single_f = -1
        for f, cf in enumerate(c):
            if cf == 2:
                pairs += 1
            elif cf == 1:
                singles += 1
                single_f = f
        if pairs == 6 and singles == 1:
            wmask |= 1 << single_f
        osum = sum(c[f] for f in _ORPHAN_FACES)
        if osum == 13:
            pres = 0
            miss = -1
            for f in _ORPHAN_FACES:
                if c[f] > 0:
                    pres += 1
                else:
                    miss = f
            if pres == 13:
                wmask |= _ORPHAN_BITS
            elif pres == 12:
                wmask |= 1 << miss
    return wmask


def _apply_riichi_checks_to_worlds(
    w_u8: np.ndarray,
    wv_u8: np.ndarray,
    ll_k: np.ndarray,
    riichi_mask: int,
    genbutsu_3x34: np.ndarray | None,
    *,
    check_tenpai: bool,
) -> None:
    """Validate Riichi tenpai (`world_valid`) and apply partial-furiten Residual Bayes penalty."""
    if riichi_mask == 0:
        return
    active_seats = tuple(z for z in range(3) if (riichi_mask >> z) & 1)
    gb_bits: list[int] | None = None
    if genbutsu_3x34 is not None:
        gb_arr = np.asarray(genbutsu_3x34, dtype=np.uint64)
        gb_bits = [int(np.sum(gb_arr[z] * _BIT_POWERS_34)) for z in range(3)]
    for kw in range(int(w_u8.shape[0])):
        if wv_u8[kw] == 0:
            continue
        for z in active_seats:
            wm = _hand_wait_mask_34(w_u8[kw, z])
            if check_tenpai and wm == 0:
                wv_u8[kw] = 0
                ll_k[kw] = 0.0
                break
            # P2-04: Riichi furiten triggers when ANY winning wait tile intersects genbutsu.
            if wm != 0 and gb_bits is not None and (wm & gb_bits[z]) != 0:
                ll_k[kw] += _FURITEN_RIICHI_LL_PENALTY


def _compute_b1_residual_bayes_ll(
    w_u8: np.ndarray,
    wv_u8: np.ndarray,
    b1_probs: np.ndarray | None,
    zone_sz: np.ndarray,
    *,
    def_count: int,
    def_temp: float,
    riichi_mask: int,
    genbutsu_3x34: np.ndarray | None,
) -> np.ndarray:
    """Balance-heuristic MIS + partial-furiten `log_lik_delta [K]` for Actor B1/B2 worlds."""
    k_w = int(w_u8.shape[0])
    ll = np.zeros((k_w,), dtype=np.float32)
    valid = wv_u8 > 0
    if not bool(np.any(valid)):
        return ll
    # P1-03: remove global +0.25*s_b1 double-counting and use exact balance-heuristic MIS
    # log(p / ((1-r)*p + r*q_def)) with log(Z_T / Z_1) = logmeanexp(-(1 - 1/T) * s_b1[main_v]).
    k_main = max(0, k_w - max(0, int(def_count)))
    if b1_probs is not None and def_count > 0 and 0 < k_main < k_w and def_temp > 1.0:
        rc = np.maximum(np.asarray(zone_sz, dtype=np.float32), 1.0)[:, None]
        log_b1 = np.log(np.maximum(np.asarray(b1_probs, dtype=np.float32) / rc, 1.0e-5))
        s_b1 = np.einsum("kzt,zt->k", w_u8.astype(np.float32), log_b1).astype(np.float64)
        main_v = valid.copy()
        main_v[k_main:] = False
        ref_v = main_v if bool(np.any(main_v)) else valid
        inv_gap = 1.0 - (1.0 / float(def_temp))
        u_ref = -inv_gap * s_b1[ref_v]
        u_max = float(np.max(u_ref))
        log_z_ratio = u_max + math.log(float(np.mean(np.exp(u_ref - u_max))))
        r_def = float(k_w - k_main) / float(k_w)
        log_q_over_p = -inv_gap * s_b1 - log_z_ratio
        ll += (-np.logaddexp(math.log(1.0 - r_def), math.log(r_def) + log_q_over_p)).astype(
            np.float32
        )
    _apply_riichi_checks_to_worlds(w_u8, wv_u8, ll, riichi_mask, genbutsu_3x34, check_tenpai=False)
    ll = np.where(wv_u8 > 0, np.clip(ll, -12.0, 12.0), 0.0).astype(np.float32)
    return ll


def _resolve_defensive_count(k_worlds: int, frac: float) -> int:
    """Resolve defensive world count snapped to `% 4` (for `K >= 8, K % 4 == 0`) for Pallas `% 32` alignment."""
    k_w = int(k_worlds)
    f = float(frac)
    if k_w < 2 or f <= 0.0:
        return 0
    raw = max(0, min(k_w - 1, round(k_w * f)))
    if raw <= 0:
        return 0
    if k_w >= 8 and (k_w % 4) == 0:
        snapped = round((k_w * f) / 4.0) * 4
        return max(4, min(k_w - 4, snapped))
    if k_w >= 4 and (k_w % 2) == 0 and raw >= 2:
        snapped = round((k_w * f) / 2.0) * 2
        return max(2, min(k_w - 2, snapped))
    return raw


def _resolve_vgrp_ckpt_path(vgrp_ckpt: str, cand_arch: str = "") -> str:
    """Resolve explicit `--vgrp-ckpt` or auto-detect `v7/v7.2/assets/vgrp_h3grp2*.bin` (OPD-P1-8)."""
    explicit = str(vgrp_ckpt or "").strip()
    if explicit:
        return explicit
    repo_root = Path(__file__).resolve().parents[2]
    names = (
        ("vgrp_h3grp2_v2_21m_s1.bin", "vgrp_h3grp2.bin")
        if str(cand_arch).strip().lower() == "21m"
        else ("vgrp_h3grp2.bin",)
    )
    for name in names:
        for cand in (
            Path("v7/v7.2/assets") / name,
            repo_root / "v7" / "v7.2" / "assets" / name,
        ):
            if cand.is_file():
                return str(cand)
    return ""


def _stage0_flags_and_hard_mask_np(
    actor_logits: np.ndarray,
    legal_counts: np.ndarray,
    desc_bk: np.ndarray,
    tok_pub_128: np.ndarray,
    *,
    margin_thr: float,
    call_prob_lo: float = 0.05,
    call_prob_hi: float = 0.95,
    opp_riichi_pmax_thr: float = 0.96,
    high_conf_pmax_thr: float = 0.96,
    tactical_only: bool = False,
    tactical_contest_gate: bool = False,
    d_kl_root: np.ndarray | None = None,
    loop_kl_exit_thr: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy Stage-0 public turn flags + VoI hard mask (0 TPU launches, bit-exact with search_opd_tpu)."""
    from hydra3_tpu.search_opd_tpu import (
        DESC_COL_DECLARE_RIICHI,
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        DESC_COL_PRIMARY_RED,
        KIND_CHI,
        KIND_DISCARD,
        KIND_KAKAN,
        KIND_RIICHI_DISCARD,
        KIND_RON,
        KIND_TSUMO,
        KIND_TSUMOGIRI,
        TOK_HERO_SEAT_ROW,
        TOK_MATCH_COL_CERT_BOTTOM,
        TOK_MATCH_COL_CERT_TOP,
        TOK_MATCH_COL_IS_HAITEI,
        TOK_MATCH_COL_LIVE_WALL,
        TOK_MATCH_COL_LIVE_WALL_LT4,
        TOK_MATCH_COL_MAX_OPP_MELDS,
        TOK_MATCH_COL_OORASU,
        TOK_MATCH_COL_OPP_RIICHI_ANY,
        TOK_MATCH_COL_ROUND_IDX2,
        TOK_MATCH_COL_ROUND_IDX3,
        TOK_MATCH_COL_ROUND_SOUTH,
        TOK_MATCH_COL_ROUND_WEST,
        TOK_MATCH_COL_SOUTH_PLUS,
        TOK_MATCH_COL_STILL_4TH_ENDS,
        TOK_MATCH_COL_WEST_CONT,
        TOK_MATCH_ROW,
        TOK_OPP_SEAT_SLICE,
        TOK_SEAT_COL_RIICHI,
    )

    lg = np.asarray(actor_logits, dtype=np.float32)
    lc = np.asarray(legal_counts, dtype=np.int32)
    desc = np.asarray(desc_bk, dtype=np.int8)
    bsz, k_max = int(lg.shape[0]), int(lg.shape[-1])
    valid = np.arange(k_max, dtype=np.int32)[None, :] < lc[:, None]
    if bsz == 0:
        z_b = np.zeros((0,), dtype=np.bool_)
        z_bk = np.zeros((0, k_max), dtype=np.bool_)
        return z_b, z_bk, z_bk, z_b, z_b, valid

    kind = desc[:, :, DESC_COL_KIND].astype(np.int32)
    face = desc[:, :, DESC_COL_PRIMARY_FACE].astype(np.int32)
    red = desc[:, :, DESC_COL_PRIMARY_RED].astype(np.int32)
    decl_rii = desc[:, :, DESC_COL_DECLARE_RIICHI].astype(np.int32)

    neg_inf = np.float32(-1.0e30)
    masked = np.where(valid, lg, neg_inf)
    rows = np.arange(bsz, dtype=np.int32)
    top1_idx = np.argmax(masked, axis=-1).astype(np.int32)
    top1_val = masked[rows, top1_idx]
    k1 = kind[rows, top1_idx][:, None]
    f1 = face[rows, top1_idx][:, None]
    r1 = red[rows, top1_idx][:, None]
    opp_discard_kind = ((kind == KIND_DISCARD) & (k1 == KIND_TSUMOGIRI)) | (
        (kind == KIND_TSUMOGIRI) & (k1 == KIND_DISCARD)
    )
    twin_of_top1 = valid & opp_discard_kind & (face == f1) & (red == r1) & (face >= 0)
    is_top1 = np.arange(k_max, dtype=np.int32)[None, :] == top1_idx[:, None]
    distinct_other = valid & (~is_top1) & (~twin_of_top1)
    has_distinct = np.any(distinct_other, axis=-1)
    best_distinct = np.max(np.where(distinct_other, lg, neg_inf), axis=-1)
    close_margin = has_distinct & ((top1_val - best_distinct) < np.float32(margin_thr))

    mx = np.max(masked, axis=-1, keepdims=True)
    ex = np.where(valid, np.exp(np.maximum(masked - mx, np.float32(-80.0))), np.float32(0.0))
    se = np.maximum(np.sum(ex, axis=-1, keepdims=True), np.float32(1.0e-30))
    ok = valid & np.any(valid, axis=-1, keepdims=True)
    probs = np.where(ok, ex / se, np.float32(0.0))
    p_top1_eff = np.sum(np.where(is_top1 | twin_of_top1, probs, np.float32(0.0)), axis=-1)

    tok_arr = np.asarray(tok_pub_128)
    match_cols = _tok_to_f32_np(
        tok_arr[
            :,
            TOK_MATCH_ROW,
            (
                TOK_MATCH_COL_WEST_CONT,
                TOK_MATCH_COL_OPP_RIICHI_ANY,
                TOK_MATCH_COL_OORASU,
                TOK_MATCH_COL_CERT_BOTTOM,
                TOK_MATCH_COL_CERT_TOP,
                TOK_MATCH_COL_STILL_4TH_ENDS,
                TOK_MATCH_COL_IS_HAITEI,
                TOK_MATCH_COL_ROUND_SOUTH,
                TOK_MATCH_COL_ROUND_WEST,
                TOK_MATCH_COL_ROUND_IDX2,
                TOK_MATCH_COL_ROUND_IDX3,
                TOK_MATCH_COL_LIVE_WALL,
                TOK_MATCH_COL_LIVE_WALL_LT4,
                TOK_MATCH_COL_SOUTH_PLUS,
                TOK_MATCH_COL_MAX_OPP_MELDS,
            ),
        ]
    )
    opp_rii_col = _tok_to_f32_np(tok_arr[:, TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_RIICHI])
    hero_rii = _tok_to_f32_np(tok_arr[:, TOK_HERO_SEAT_ROW, TOK_SEAT_COL_RIICHI]) > 0.5

    is_rii = (lc >= 2) & np.any(valid & ((kind == KIND_RIICHI_DISCARD) | (decl_rii > 0)), axis=-1)
    has_meld = (lc >= 2) & np.any(valid & (kind >= KIND_CHI) & (kind <= KIND_KAKAN), axis=-1)
    is_opp_rii = (match_cols[:, 1] > 0.5) | np.any(opp_rii_col > 0.5, axis=-1)
    is_oorasu = (match_cols[:, 2] > 0.5) | (match_cols[:, 0] > 0.5)
    # RC-7 unified ura-certified CertBottom (identical to search_opd_tpu.extract_public_turn_flags):
    # Tsumo uses col 114 (exact combinatorial ura DP + live_wall > 0); Ron uses col 116 ONLY when
    # non-Riichi (0 ura reachable) and non-Haitei (never suppress Riichi Ron on pre-ura col 116!).
    is_cb_tsumo = match_cols[:, 3] > 0.5
    is_haitei_end = match_cols[:, 6] > 0.5
    is_cb_ron = (match_cols[:, 5] > 0.5) & (~hero_rii) & (~is_haitei_end)
    cb_mask = (
        valid
        & (lc[:, None] >= 2)
        & (
            ((kind == KIND_TSUMO) & is_cb_tsumo[:, None])
            | ((kind == KIND_RON) & is_cb_ron[:, None])
        )
    )
    is_ct = match_cols[:, 4] > 0.5
    ct_mask = valid & ((kind == KIND_RON) | (kind == KIND_TSUMO)) & is_ct[:, None]

    opp_rii_hard = is_opp_rii & (p_top1_eff < opp_riichi_pmax_thr)
    not_slam_dunk = p_top1_eff < np.float32(high_conf_pmax_thr)
    rii_hard = is_rii & not_slam_dunk
    has_cb = np.any(cb_mask, axis=-1)
    p_call = np.sum(
        np.where(valid & (kind >= KIND_CHI) & (kind <= KIND_KAKAN), probs, np.float32(0.0)),
        axis=-1,
    )
    contested_call = (
        has_meld & (p_call >= np.float32(call_prob_lo)) & (p_call <= np.float32(call_prob_hi))
    )
    if tactical_only:
        if tactical_contest_gate:
            opp_rii_hard = is_opp_rii & (p_top1_eff < np.float32(0.92))
            rii_hard = is_rii & (p_top1_eff < np.float32(0.92))
            contested_call = has_meld & (p_call >= np.float32(0.08)) & (p_call <= np.float32(0.92))
            tact_gate = close_margin
        else:
            tact_gate = not_slam_dunk
        opp_2melds_hard = (match_cols[:, 14] > np.float32(0.375)) & tact_gate
        is_south_or_west = (
            (match_cols[:, 7] > 0.5) | (match_cols[:, 8] > 0.5) | (match_cols[:, 13] > 0.5)
        )
        is_oorasu_round = (
            is_oorasu | (match_cols[:, 8] > 0.5) | (is_south_or_west & (match_cols[:, 10] > 0.5))
        )
        is_south3_raw = is_south_or_west & (match_cols[:, 9] > 0.5)
        # Exempt Oorasu (round >= 7 / South-4+ / West) from close_margin under
        # tactical_contest_gate so confident 0-ply placement traps & Sashikomi shortlists run.
        is_south34_oorasu = (is_oorasu_round & not_slam_dunk) | (is_south3_raw & tact_gate)
        lw_norm = match_cols[:, 11]
        lw_est = np.rint(lw_norm * np.float32(70.0)).astype(np.int32)
        is_exact_haitei = is_haitei_end | ((match_cols[:, 12] > 0.5) & (lw_est == 0))
        is_late_wall_raw = (match_cols[:, 12] > 0.5) | ((lw_norm > 0.0) & (lw_est <= 12))
        is_late_wall = is_exact_haitei | (is_late_wall_raw & tact_gate)
        hard = (lc >= 2) & (
            opp_rii_hard
            | opp_2melds_hard
            | rii_hard
            | contested_call
            | is_south34_oorasu
            | is_late_wall
            | has_cb
        )
        return hard, cb_mask, ct_mask, is_rii, is_oorasu, valid

    oo_hard = is_oorasu & not_slam_dunk
    non_tact_borderline = (
        close_margin & (~is_opp_rii) & (~is_rii) & (~contested_call) & (~is_oorasu) & (~has_cb)
    )
    if d_kl_root is not None and float(loop_kl_exit_thr) > 0.0:
        dkl_arr = np.asarray(d_kl_root, dtype=np.float32)
        loop_exit_skip = non_tact_borderline & (dkl_arr < np.float32(loop_kl_exit_thr))
        close_margin_eff = close_margin & (~loop_exit_skip)
    else:
        close_margin_eff = close_margin
    hard = (lc >= 2) & (
        close_margin_eff | rii_hard | contested_call | opp_rii_hard | oo_hard | has_cb
    )
    return hard, cb_mask, ct_mask, is_rii, is_oorasu, valid


def _stratified_k1_to_k2_perm(k1: int, k2: int, def_k1: int) -> np.ndarray | None:
    """Permute `0..k1-1` so nested prefix `0..k2-1` has identical defensive mixture fraction."""
    if k2 >= k1 or def_k1 <= 0 or def_k1 >= k1 or k2 < 2:
        return None
    k_main = k1 - def_k1
    def_k2 = max(1, min(k2 - 1, round(float(k2) * (float(def_k1) / float(k1)))))
    def_k2 = min(def_k2, def_k1)
    main_k2 = min(k2 - def_k2, k_main)
    def_k2 = k2 - main_k2
    return np.concatenate(
        [
            np.arange(0, main_k2, dtype=np.int32),
            np.arange(k_main, k_main + def_k2, dtype=np.int32),
            np.arange(main_k2, k_main, dtype=np.int32),
            np.arange(k_main + def_k2, k1, dtype=np.int32),
        ]
    )


def _apply_b2_logit_bias_probs_np(probs: np.ndarray | None, bias: float) -> np.ndarray | None:
    """Shift B2 wait probabilities in logit space by `bias` (NumPy fallback for older C++ ext)."""
    if probs is None or float(bias) == 0.0:
        return probs
    p = np.clip(np.asarray(probs, dtype=np.float32), np.float32(1.0e-6), np.float32(1.0 - 1.0e-6))
    logits = np.log(p / (np.float32(1.0) - p)) + np.float32(bias)
    return np.ascontiguousarray(_sigmoid_np(logits), dtype=np.float32)


def _map_dealin_to_bk_np(
    deal_in_34: np.ndarray, desc_bk: np.ndarray, legal_counts: np.ndarray
) -> np.ndarray:
    """Map `[G, 34]` tile DealIn probs onto `[G, 32]` legal discard slots (0.0 on non-discards)."""
    di = np.asarray(deal_in_34, dtype=np.float32)
    desc = np.asarray(desc_bk, dtype=np.int8)
    lc = np.asarray(legal_counts, dtype=np.int32)
    g_sz, k_max = int(desc.shape[0]), int(desc.shape[1])
    if g_sz == 0:
        return np.zeros((0, k_max), dtype=np.float32)
    valid = np.arange(k_max, dtype=np.int32)[None, :] < lc[:, None]
    kind = desc[:, :, _DESC_COL_KIND].astype(np.int32)
    face = desc[:, :, _DESC_COL_PRIMARY_FACE].astype(np.int32)
    is_disc = (
        valid
        & ((kind == _KIND_DISCARD) | (kind == _KIND_TSUMOGIRI) | (kind == _KIND_RIICHI_DISCARD))
        & (face >= 0)
        & (face < 34)
    )
    safe_face = np.where(is_disc, face, 0)
    rows = np.arange(g_sz, dtype=np.int32)[:, None]
    return np.where(is_disc, di[rows, safe_face], np.float32(0.0)).astype(np.float32)


def _map_ron_util_to_bk_np(
    ron_util_34: np.ndarray,
    ron_util_red5: np.ndarray | None,
    desc_bk: np.ndarray,
    legal_counts: np.ndarray,
) -> np.ndarray:
    """Map `[G, 34]` (+ optional `[G, 3]` red-5) Ron utility deltas onto `[G, 32]` discard slots."""
    from hydra3_tpu.search_opd_tpu import DESC_COL_PRIMARY_RED

    rud = np.asarray(ron_util_34, dtype=np.float32)
    desc = np.asarray(desc_bk, dtype=np.int8)
    lc = np.asarray(legal_counts, dtype=np.int32)
    g_sz, k_max = int(desc.shape[0]), int(desc.shape[1])
    if g_sz == 0:
        return np.zeros((0, k_max), dtype=np.float32)
    valid = np.arange(k_max, dtype=np.int32)[None, :] < lc[:, None]
    kind = desc[:, :, _DESC_COL_KIND].astype(np.int32)
    face = desc[:, :, _DESC_COL_PRIMARY_FACE].astype(np.int32)
    red = desc[:, :, DESC_COL_PRIMARY_RED].astype(np.int32)
    is_disc = (
        valid
        & ((kind == _KIND_DISCARD) | (kind == _KIND_TSUMOGIRI) | (kind == _KIND_RIICHI_DISCARD))
        & (face >= 0)
        & (face < 34)
    )
    safe_face = np.where(is_disc, face, 0)
    rows = np.arange(g_sz, dtype=np.int32)[:, None]
    out = np.where(is_disc, rud[rows, safe_face], np.float32(0.0)).astype(np.float32)
    if ron_util_red5 is not None:
        r5 = np.asarray(ron_util_red5, dtype=np.float32)
        for suit_i, f5 in enumerate((4, 13, 22)):
            is_r5 = is_disc & (face == f5) & (red > 0)
            out = np.where(is_r5, r5[:, suit_i : suit_i + 1], out).astype(np.float32)
    return out


def _extract_opp_riichi_np(tok_pub_128: np.ndarray) -> np.ndarray:
    """Extract `[B]` bool mask for any opponent Riichi from public tokens."""
    from hydra3_tpu.search_opd_tpu import (
        TOK_MATCH_COL_OPP_RIICHI_ANY,
        TOK_MATCH_ROW,
        TOK_OPP_SEAT_SLICE,
        TOK_SEAT_COL_RIICHI,
    )

    arr = np.asarray(tok_pub_128)
    if int(arr.shape[0]) == 0:
        return np.zeros((0,), dtype=np.bool_)
    m_opp = _tok_to_f32_np(arr[:, TOK_MATCH_ROW, TOK_MATCH_COL_OPP_RIICHI_ANY]) > 0.5
    s_opp = np.any(_tok_to_f32_np(arr[:, TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_RIICHI]) > 0.5, axis=-1)
    return (m_opp | s_opp).astype(np.bool_)


def _extract_hero_rank_np(tok_pub_128: np.ndarray) -> np.ndarray:
    """Extract 1-indexed Hero rank (`1..4`) from `Seat[34]` cols `20..23` (default `1` if unset)."""
    from hydra3_tpu.search_opd_tpu import TOK_HERO_SEAT_ROW

    arr = np.asarray(tok_pub_128)
    if int(arr.shape[0]) == 0:
        return np.zeros((0,), dtype=np.int32)
    r_cols = _tok_to_f32_np(arr[:, TOK_HERO_SEAT_ROW, 20:24])
    has_oh = np.max(r_cols, axis=-1) > 0.5
    return np.where(has_oh, np.argmax(r_cols, axis=-1) + 1, 1).astype(np.int32)


def _compute_ess_bayes_weights_np(
    log_lik_delta: np.ndarray,
    world_valid: np.ndarray,
    target_ess_ratio: float = 0.45,
    *,
    bypass_ess_temper: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy 12-step bisection Kish-ESS Bayes weights (bit-exact with search_opd_tpu).

    When `bypass_ess_temper=True` (or `target_ess_ratio <= 0.0`), normalizes `log_lik_delta`
    directly at `beta = 1.0` over valid worlds without power-law ESS re-tempering (preserving
    exact Horvitz-Thompson weights `w_j = p_j / pi_j` from Unique-PPS InfoNCE).
    """
    ll = np.asarray(log_lik_delta, dtype=np.float32)
    valid = (np.asarray(world_valid) > 0) & np.isfinite(ll)
    n_valid = np.sum(valid.astype(np.float32), axis=-1)
    valid_frac = (n_valid / max(float(ll.shape[-1]), 1.0)).astype(np.float32)
    has_valid = n_valid > 0.0

    lmax = np.max(np.where(valid, ll, np.float32(-1.0e30)), axis=-1, keepdims=True)
    delta = np.where(valid, ll - lmax, np.float32(0.0))

    def _eval_ess(beta_col: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ex = np.where(
            valid, np.exp(np.maximum(np.float32(-80.0), beta_col * delta)), np.float32(0.0)
        )
        se = np.sum(ex, axis=-1)
        se2 = np.sum(ex * ex, axis=-1)
        ess = np.where(se2 > 1.0e-30, (se * se) / np.maximum(se2, 1.0e-30), n_valid)
        return np.where(has_valid, ess / np.maximum(n_valid, 1.0), np.float32(0.0)), ex, se

    ones_g = np.ones_like(n_valid, dtype=np.float32)
    ess_1, e_1, se_1 = _eval_ess(ones_g[..., None])
    if bool(bypass_ess_temper) or float(target_ess_ratio) <= 0.0:
        ess_ratio, e_star, se_star = ess_1, e_1, se_1
    else:
        floor_r = np.float32(min(max(float(target_ess_ratio), 1.0e-4), 1.0))
        lo, hi = np.zeros_like(n_valid, dtype=np.float32), ones_g
        for _ in range(12):
            mid = np.float32(0.5) * (lo + hi)
            ok = _eval_ess(mid[..., None])[0] >= floor_r
            lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)

        beta_star = np.where(has_valid, np.where(ess_1 >= floor_r, ones_g, lo), np.float32(0.0))
        ess_ratio, e_star, se_star = _eval_ess(beta_star[..., None])
    w_norm = np.where(
        valid & has_valid[..., None],
        e_star / np.maximum(se_star[..., None], np.float32(1.0e-30)),
        np.float32(0.0),
    )
    return w_norm.astype(np.float32), ess_ratio.astype(np.float32), valid_frac.astype(np.float32)


def _extract_hero_top2_south_np(tok_pub_128: np.ndarray) -> np.ndarray:
    """Extract `[B]` bool: True when round >= South-1 (round_idx >= 4) AND Hero is 1st or 2nd."""
    from hydra3_tpu.search_opd_tpu import TOK_HERO_SEAT_ROW, TOK_MATCH_ROW

    arr = np.asarray(tok_pub_128)
    if int(arr.shape[0]) == 0:
        return np.zeros((0,), dtype=np.bool_)
    m_cols = _tok_to_f32_np(arr[:, TOK_MATCH_ROW, (1, 2, 108)])
    is_south_plus = (m_cols[:, 2] > 0.5) | (m_cols[:, 0] > 0.5) | (m_cols[:, 1] > 0.5)
    r_cols = _tok_to_f32_np(arr[:, TOK_HERO_SEAT_ROW, (20, 21)])
    is_top2 = (r_cols[:, 0] > 0.5) | (r_cols[:, 1] > 0.5)
    return (is_south_plus & is_top2).astype(np.bool_)


def _compute_safe_early_s2_skip_mask_np(
    lg_np: np.ndarray,
    lc_np: np.ndarray,
    desc_np: np.ndarray,
    tok_pub_128: np.ndarray,
    valid_np: np.ndarray,
    rii_np: np.ndarray,
    oo_np: np.ndarray,
    lw_est_np: np.ndarray,
    *,
    margin_thr: float = 0.65,
) -> np.ndarray:
    """Return `[B]` bool mask of early East-1/2/3 safe non-call non-Riichi turns to skip Stage-2."""
    from hydra3_tpu.search_opd_tpu import (
        DESC_COL_PRIMARY_RED,
        TOK_MATCH_COL_OPP_RIICHI_ANY,
        TOK_MATCH_ROW,
        TOK_OPP_SEAT_SLICE,
        TOK_SEAT_COL_RIICHI,
    )

    bsz, k_max = int(lg_np.shape[0]), int(lg_np.shape[-1])
    if bsz == 0:
        return np.zeros((0,), dtype=np.bool_)
    neg_inf = np.float32(-1.0e30)
    masked = np.where(valid_np, lg_np, neg_inf)
    rows = np.arange(bsz, dtype=np.int32)
    top1_idx = np.argmax(masked, axis=-1).astype(np.int32)
    top1_val = masked[rows, top1_idx]
    kind = desc_np[:, :, _DESC_COL_KIND].astype(np.int32)
    face = desc_np[:, :, _DESC_COL_PRIMARY_FACE].astype(np.int32)
    red = desc_np[:, :, DESC_COL_PRIMARY_RED].astype(np.int32)
    k1 = kind[rows, top1_idx][:, None]
    f1 = face[rows, top1_idx][:, None]
    r1 = red[rows, top1_idx][:, None]
    opp_k = ((kind == _KIND_DISCARD) & (k1 == _KIND_TSUMOGIRI)) | (
        (kind == _KIND_TSUMOGIRI) & (k1 == _KIND_DISCARD)
    )
    twin_of_top1 = valid_np & opp_k & (face == f1) & (red == r1) & (face >= 0)
    is_top1 = np.arange(k_max, dtype=np.int32)[None, :] == top1_idx[:, None]
    distinct_other = valid_np & (~is_top1) & (~twin_of_top1)
    has_distinct = np.any(distinct_other, axis=-1)
    best_distinct = np.max(np.where(distinct_other, lg_np, neg_inf), axis=-1)
    dedup_margin = np.where((lc_np >= 2) & has_distinct, top1_val - best_distinct, np.float32(1e6))

    all_pure_discard = np.all(
        (~valid_np) | (kind == _KIND_DISCARD) | (kind == _KIND_TSUMOGIRI), axis=-1
    )
    tok_arr = np.asarray(tok_pub_128)
    # Match[38]: col 0=East wind, cols 3/4/5=E1/E2/E3 (round_idx 0/1/2), col 100=max_opp_melds*0.25,
    # col 102=opp_riichi_any, col 108=(round_idx >= 4).
    m_cols = _tok_to_f32_np(
        tok_arr[:, TOK_MATCH_ROW, (0, 3, 4, 5, 100, TOK_MATCH_COL_OPP_RIICHI_ANY, 108)]
    )
    is_east_1_3 = (
        (m_cols[:, 0] > 0.5)
        & ((m_cols[:, 1] > 0.5) | (m_cols[:, 2] > 0.5) | (m_cols[:, 3] > 0.5))
        & (m_cols[:, 6] <= 0.5)
    )
    opp_rii_cols = _tok_to_f32_np(tok_arr[:, TOK_OPP_SEAT_SLICE, (27, TOK_SEAT_COL_RIICHI)])
    opp_rii_any = (m_cols[:, 5] > 0.5) | np.any(opp_rii_cols > 0.5, axis=(1, 2))
    opp_meld_col = _tok_to_f32_np(tok_arr[:, TOK_OPP_SEAT_SLICE, 93])
    opp_2melds = (m_cols[:, 4] > 0.375) | np.any(opp_meld_col > 0.375, axis=-1)
    return (
        is_east_1_3
        & (~oo_np)
        & (lw_est_np > 20)
        & all_pure_discard
        & (~rii_np)
        & (~opp_rii_any)
        & (~opp_2melds)
        & (dedup_margin > np.float32(margin_thr))
    ).astype(np.bool_)


def _empty_debug_meta(
    bsz: int,
    lg_np: np.ndarray,
    raw_prior: np.ndarray,
    chosen: np.ndarray,
    hard_np: np.ndarray,
    stage2_used_np: np.ndarray,
) -> dict[str, np.ndarray]:
    """Allocate uniform-schema `last_batch_debug` payload when `dump_replays` is enabled."""
    return {
        "logits": lg_np,
        "base_action": raw_prior,
        "search_action": chosen,
        "hard_turn": hard_np,
        "stage2_used": stage2_used_np,
        "q_s1_base": np.zeros((bsz,), dtype=np.float32),
        "q_s1_cand": np.zeros((bsz,), dtype=np.float32),
        "q_s2_base": np.zeros((bsz,), dtype=np.float32),
        "q_s2_cand": np.zeros((bsz,), dtype=np.float32),
        "z_crn": np.zeros((bsz,), dtype=np.float32),
        "gamma": np.zeros((bsz,), dtype=np.float32),
        "latched_frac": np.zeros((bsz,), dtype=np.float32),
        "di_base": np.zeros((bsz,), dtype=np.float32),
        "di_cand": np.zeros((bsz,), dtype=np.float32),
        "is_lw": np.zeros((bsz,), dtype=np.bool_),
        "is_sashikomi": np.zeros((bsz,), dtype=np.bool_),
    }


def _build_world_style_map(k_worlds: int, n_extra_styles: int) -> np.ndarray:
    """Interleaved Pluribus style assignment across `K_2` worlds (50% bp + 50% extra styles)."""
    k_n = max(1, int(k_worlds))
    smap = np.zeros((k_n,), dtype=np.int32)
    if n_extra_styles <= 0 or k_n <= 1:
        return smap
    for k in range(1, k_n, 2):
        smap[k] = 1 + ((k // 2) % n_extra_styles)
    return smap


def _pad_to_gwave(arr: np.ndarray, g_target: int) -> np.ndarray:
    """Pad axis-0 of `arr` up to exact static `g_target` by repeating row 0."""
    n_cur = int(arr.shape[0])
    if n_cur >= g_target:
        return np.ascontiguousarray(arr[:g_target])
    tail = np.repeat(arr[:1], g_target - n_cur, axis=0)
    return np.ascontiguousarray(np.concatenate([arr, tail], axis=0))


def _device_put_tuple(items: tuple[Any, ...], sharding: Any) -> tuple[Any, ...]:
    import jax

    if sharding is not None:
        return jax.device_put(items, sharding)
    return jax.device_put(items)


def _prefetch_d2h(arr: Any) -> None:
    """Kick off non-blocking D2H DMA immediately after TPU kernel enqueue."""
    fn = getattr(arr, "copy_to_host_async", None)
    if fn is not None:
        fn()


def _flat_slice_start(slices: dict[str, Any], key: str) -> int:
    v = slices[key]
    return int(v[0]) if isinstance(v, (tuple, list)) else int(v)


def _resolve_belief_search_threads(
    requested_threads: int,
    cpu_count: int | None = None,
) -> int:
    """Resolve `BeliefSearchPool` C++ WorkPool thread count (explicit > 0 wins; else 16t cap).

    Matches `train_tpu_v72.py`'s Zen-4 16t sweet spot so physical cores remain free for PJRT
    H2D DMA and async host staging workers, eliminating 24t WorkPool spin-barrier thrashing.
    """
    req = int(requested_threads)
    if req > 0:
        return req
    n_cpus = int(cpu_count if cpu_count is not None else (os.cpu_count() or 12))
    if n_cpus >= 24:
        return min(_DEFAULT_SEARCH_POOL_MAX_THREADS, max(4, n_cpus - 8))
    return min(_DEFAULT_SEARCH_POOL_MAX_THREADS, max(4, n_cpus // 2))


def _resolve_s2_buckets(max_s2_cap: int) -> tuple[int, ...]:
    """Static Stage-2 batch buckets `(64, 128, 256, 512, 768, 1024, 1536, 2048)` bounded by `<= max_s2_cap`."""
    cap = max(1, int(max_s2_cap))
    b = [x for x in (64, 128, 256, 512, 768, 1024, 1536, 2048) if x <= cap]
    if cap not in b:
        b.append(cap)
    return tuple(sorted(set(b)))


def _pick_s2_bucket(n_lanes: int, buckets: tuple[int, ...]) -> int:
    for b in buckets:
        if n_lanes <= b:
            return b
    return buckets[-1]


def _pick_infonce_g_bucket(n_roots: int) -> int:
    """Pick smallest static InfoNCE root bucket in `_INFONCE_G_BUCKETS = (16, 32, 64, 128)`."""
    return _pick_s2_bucket(max(1, int(n_roots)), _INFONCE_G_BUCKETS)


def _plan_s2_ragged_waves(
    pair_g_global: np.ndarray,
    pair_cand_slots: np.ndarray,
    pair_max_ply: np.ndarray,
    pair_style_id: np.ndarray,
    k_worlds: int,
    s2_cap: int,
    buckets: tuple[int, ...],
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, int, int]]:
    """Plan balanced ragged `(pair_g, pair_cand_slots, pair_max_ply, bucket, style_id)` waves.

    Groups ONLY by `style_id` (and keeps zero-depth pairs isolated from positive-depth pairs
    since C++ `max_ply == 0` means unlimited), NEVER splitting by candidate count `m_g` or mixed
    positive rollout depths. Balances a lone large wave into 2 ping-pong waves when splitting
    does not increase total padded lanes.
    """
    n_tot = int(pair_g_global.size)
    if n_tot <= 0:
        return []
    kw = max(1, int(k_worlds))
    max_pairs = max(1, int(s2_cap) // kw)
    planned: list[tuple[np.ndarray, np.ndarray, np.ndarray, int, int]] = []
    distinct_styles = sorted({int(x) for x in pair_style_id.tolist()})
    for s_id in distinct_styles:
        s_mask = pair_style_id == s_id
        zero_m = s_mask & (pair_max_ply <= 0)
        pos_m = s_mask & (pair_max_ply > 0)
        sub_masks = (pos_m, zero_m) if (bool(np.any(pos_m)) and bool(np.any(zero_m))) else (s_mask,)
        for sm in sub_masks:
            idx = np.flatnonzero(sm)
            n_p = int(idx.size)
            if n_p == 0:
                continue
            # Cluster shorter-depth pairs first so multi-chunk waves avoid dragging deep tails.
            order = np.argsort(pair_max_ply[idx], kind="stable")
            idx = idx[order]
            n_chunks = (n_p + max_pairs - 1) // max_pairs
            base_sz, rem = divmod(n_p, n_chunks)
            off = 0
            for c_i in range(n_chunks):
                sz = base_sz + (1 if c_i < rem else 0)
                sub = idx[off : off + sz]
                off += sz
                b_w = _pick_s2_bucket(sz * kw, buckets)
                planned.append(
                    (
                        pair_g_global[sub],
                        pair_cand_slots[sub],
                        pair_max_ply[sub],
                        b_w,
                        int(s_id),
                    )
                )
    if len(planned) == 1:
        pg, pcs, pmp, b_single, s_id = planned[0]
        n_p = int(pg.size)
        if n_p >= 2 and int(s2_cap) >= 512:
            mid = (n_p + 1) // 2
            b_hi = _pick_s2_bucket(mid * kw, buckets)
            b_lo = _pick_s2_bucket((n_p - mid) * kw, buckets)
            if b_hi >= 256 and (b_hi + b_lo) <= b_single:
                planned = [
                    (pg[:mid], pcs[:mid], pmp[:mid], b_hi, s_id),
                    (pg[mid:], pcs[mid:], pmp[mid:], b_lo, s_id),
                ]
    elif len(planned) > 2:
        planned.sort(key=lambda w: -int(w[3]))
    return planned


def _plan_s2_subwaves(
    g_cnt: int,
    lanes_per_root: int,
    s2_cap: int,
    buckets: tuple[int, ...],
) -> list[tuple[np.ndarray, int]]:
    """Plan balanced `(sub_idx, bucket)` sub-waves without pointless `1920 -> 2x960` splits."""
    if g_cnt <= 0:
        return []
    lpr = max(1, int(lanes_per_root))
    g_wave = max(1, int(s2_cap) // lpr)
    raw_chunks: list[np.ndarray] = [
        np.arange(off, min(g_cnt, off + g_wave), dtype=np.int32) for off in range(0, g_cnt, g_wave)
    ]

    def _maybe_split_pair(arr: np.ndarray) -> list[tuple[np.ndarray, int]]:
        gs = int(arr.size)
        b_single = _pick_s2_bucket(gs * lpr, buckets)
        if gs >= 2 and s2_cap >= 1024:
            mid = (gs + 1) // 2
            b_hi = _pick_s2_bucket(mid * lpr, buckets)
            b_lo = _pick_s2_bucket((gs - mid) * lpr, buckets)
            # Only split when splitting strictly shrinks total padded lanes (never 1920 -> 2x1024).
            if (b_hi + b_lo) < b_single:
                return [(arr[:mid], b_hi), (arr[mid:], b_lo)]
        return [(arr, b_single)]

    planned: list[tuple[np.ndarray, int]] = []
    for chunk in raw_chunks:
        planned.extend(_maybe_split_pair(chunk))
    return planned


def _unpack_encoded_b39(enc: Any, b_sz: int) -> Any:
    """Unpack 3-game tiled `enc_sb [n_sb, 128, W]` into `[b_sz, 39, W]` in 1 fused pass."""
    import jax.numpy as jnp

    if enc.shape[1] != 39:
        n_use = (b_sz + 2) // 3
        e = enc[:n_use]
        out = jnp.stack([e[:, 0:39, :], e[:, 39:78, :], e[:, 78:117, :]], axis=1).reshape(
            n_use * 3, 39, enc.shape[-1]
        )
        return out if n_use * 3 == b_sz else out[:b_sz]
    return enc


def _make_rollout_packer(model_cfg: Any, kernel_ops: dict[str, Any]) -> Any | None:
    """Build reusable `rollout_mega_6l.pack_weights` JIT when Tier-1.5/2 rollout is active."""
    import jax
    from hydra3_tpu.config import supports_vertical_vmem_backbone

    mega = kernel_ops.get("rollout_mega_6l")
    can_pack = (
        mega is not None
        and hasattr(mega, "pack_weights")
        and supports_vertical_vmem_backbone(model_cfg)
        and model_cfg.enable_graph_bias
    )
    if not can_pack:
        return None
    return jax.jit(lambda p: mega.pack_weights(p, model_cfg))


def _masked_log_softmax_probs_np(
    logits: np.ndarray, valid_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy NaN-safe masked log-softmax & probs (bit-exact with search_opd_tpu)."""
    lg = np.asarray(logits, dtype=np.float32)
    neg_inf = np.float32(-1.0e30)
    masked = np.where(valid_mask, lg, neg_inf)
    mx = np.max(masked, axis=-1, keepdims=True)
    ex = np.where(valid_mask, np.exp(np.maximum(masked - mx, np.float32(-80.0))), np.float32(0.0))
    se = np.maximum(np.sum(ex, axis=-1, keepdims=True), np.float32(1.0e-30))
    ok = valid_mask & np.any(valid_mask, axis=-1, keepdims=True)
    log_p = np.where(ok, lg - (mx + np.log(se)), neg_inf).astype(np.float32)
    probs = np.where(ok, ex / se, np.float32(0.0)).astype(np.float32)
    return log_p, probs


def _soft_value_star_np(
    q_vals: np.ndarray, prior_mix: np.ndarray, act_ok: np.ndarray, tb_bc: np.ndarray
) -> np.ndarray:
    """Pure-NumPy Dual-KL variational value `V_{tau,beta}^*(Q)`."""
    neg_inf = np.float32(-1.0e30)
    sc = np.where(act_ok, prior_mix + q_vals / tb_bc, neg_inf)
    mx = np.max(sc, axis=-1, keepdims=True)
    ex = np.where(act_ok, np.exp(np.maximum(sc - mx, np.float32(-80.0))), np.float32(0.0))
    se = np.sum(ex, axis=-1)
    return np.where(
        np.any(act_ok, axis=-1),
        tb_bc[..., 0] * (mx[..., 0] + np.log(np.maximum(se, np.float32(1.0e-30)))),
        np.float32(0.0),
    ).astype(np.float32)


def _weighted_pair_var_np(
    d_gk: np.ndarray, w_gk: np.ndarray, sum_w2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy weighted mean and Kish-Bessel variance of `E_w[d]` over axis 1."""
    mu = np.einsum("gk,gk->g", w_gk, d_gk).astype(np.float32)
    var_pop = np.einsum("gk,gk->g", w_gk, (d_gk - mu[:, None]) ** 2).astype(np.float32)
    bessel = np.where(
        sum_w2 < np.float32(1.0 - 1.0e-5),
        np.float32(1.0) / np.maximum(np.float32(1.0) - sum_w2, np.float32(1.0e-5)),
        np.float32(1.0),
    )
    return mu, np.maximum(var_pop * bessel * sum_w2, np.float32(0.0)).astype(np.float32)


def _purify_hard_topk_support_np(
    sigma_star: np.ndarray,
    q_completed: np.ndarray,
    legal_counts: np.ndarray,
    *,
    top_k: int = 3,
    min_prob: float = 0.05,
) -> np.ndarray:
    """Pure-NumPy mirror of `search_opd_tpu.purify_hard_topk_support`."""
    k_max = int(sigma_star.shape[-1])
    lc = np.asarray(legal_counts, dtype=np.int32)
    valid = np.arange(k_max, dtype=np.int32)[None, :] < lc[:, None]
    sig = np.where(
        valid,
        np.maximum(np.asarray(sigma_star, dtype=np.float32), np.float32(0.0)),
        np.float32(0.0),
    )
    q_f = np.where(valid, np.asarray(q_completed, dtype=np.float32), np.float32(-1.0e30))
    has_valid = np.any(valid, axis=-1, keepdims=True)
    has_sig = np.sum(sig, axis=-1, keepdims=True) > np.float32(1.0e-30)
    _, q_soft = _masked_log_softmax_probs_np(q_f, valid)
    base_p = np.where(has_sig, sig, q_soft).astype(np.float32)
    if int(top_k) <= 0:
        z0 = np.sum(base_p, axis=-1, keepdims=True)
        return np.where(
            has_valid & (z0 > np.float32(1.0e-30)),
            base_p / np.maximum(z0, np.float32(1.0e-30)),
            np.float32(0.0),
        ).astype(np.float32)

    k_eff = max(1, min(int(top_k), k_max))
    rank_score = np.where(valid, base_p, np.float32(-1.0))
    top_idx = np.argsort(-rank_score, axis=-1, kind="stable")[:, :k_eff].astype(np.int32)
    best_idx = top_idx[:, 0]
    k_ar = np.arange(k_max, dtype=np.int32)[None, :]
    is_best = (k_ar == best_idx[:, None]) & valid
    in_topk = np.zeros_like(valid, dtype=np.bool_)
    np.put_along_axis(in_topk, top_idx, True, axis=-1)
    in_topk = in_topk & valid
    keep = valid & (is_best | (in_topk & (base_p >= np.float32(min_prob))))
    kept = np.where(keep, base_p, np.float32(0.0))
    z = np.sum(kept, axis=-1, keepdims=True)
    fallback = (k_ar == best_idx[:, None]).astype(np.float32)
    return np.where(
        has_valid,
        np.where(z > np.float32(1.0e-30), kept / np.maximum(z, np.float32(1.0e-30)), fallback),
        np.float32(0.0),
    ).astype(np.float32)


def _run_stage2_post_np(
    actor_logits: np.ndarray,
    legal_counts: np.ndarray,
    q_priv_0: np.ndarray | None,
    w_norm: np.ndarray,
    ess_ratio: np.ndarray,
    valid_frac: np.ndarray,
    *,
    shortlist_mask: np.ndarray | None = None,
    u_leaf: np.ndarray | None = None,
    q_1ply: np.ndarray | None = None,
    eq_logits: np.ndarray | None = None,
    cert_bottom_mask: np.ndarray | None = None,
    cert_top_mask: np.ndarray | None = None,
    desc_bk: np.ndarray | None = None,
    leaf_latched: np.ndarray | None = None,
    w_norm_s2: np.ndarray | None = None,
    dealin_probs_bk: np.ndarray | None = None,
    hero_top2_south: np.ndarray | None = None,
    is_sashikomi: np.ndarray | None = None,
    is_tactical_high: np.ndarray | None = None,
    tau_opd: float | np.ndarray = 0.10,
    beta_eq: float = 0.02,
    c_q: float = 0.45,
    valid_min_frac: float = 0.50,
    ess_min_ratio: float = 0.25,
    jensen_thresh: float = 0.15,
    jensen_scale: float = 0.20,
    welch_z0: float = 1.50,
    sigma_epi: float = 0.015,
    surp_floor: float = 0.25,
    surp_cap: float = 3.0,
    stage2_rollout_blend: float = 1.0,
    mfmc_gamma_min: float = 0.60,
    mfmc_gamma_max: float = 0.90,
    allow_self_eq: bool = False,
    enable_safety_guard: bool = True,
    use_safety_guard: bool = True,
    use_split_half_guard: bool = True,
    guard_z_min: float = 1.50,
    guard_min_pi: float = 0.08,
    guard_exempt_min_pi: float = 0.01,
    di_drop_exempt_delta: float = 0.04,
    guard_kan_min_pi: float = 0.30,
    guard_kan_z_min: float = 2.0,
    guard_blueprint_veto_pi: float = 0.85,
    guard_blueprint_veto_z: float = 2.20,
    di_guard_delta: float = 0.015,
    di_guard_z_min: float = 2.00,
    sparta_ev_mode: bool = False,
    sparta_dq_min: float = 0.015,
    sparta_dq_min_tactical: float = 0.010,
    sparta_z_min: float = 0.0,
    sparta_risky_di_dq_min: float = 0.0,
    sparta_risky_di_z_min: float = 0.0,
    obscuro_k: int = 0,
    obscuro_min_p: float = 0.05,
    skip_stage1_privq: bool = False,
) -> dict[str, np.ndarray]:
    """H4 pure vectorized NumPy mirror of `compute_purified_search_target` + Obscuro top-k.

    Eliminates the 17-tensor H2D + D2H stall for the sub-0.1ms Stage-2 post-reduction while
    matching JAX `_stage2_post_jit` within `< 1e-5` across both `welch_z` and `sparta_ev` modes.
    """
    from hydra3_tpu.search_opd_tpu import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        DESC_COL_PRIMARY_RED,
        KIND_ANKAN,
        KIND_DISCARD,
        KIND_KAKAN,
        KIND_RIICHI_DISCARD,
        KIND_TSUMOGIRI,
    )

    if float(beta_eq) > 0.0 and eq_logits is None and not allow_self_eq:
        raise ValueError(
            "_run_stage2_post_np: beta_eq > 0 requires explicit eq_logits "
            "(or beta_eq=0.0 / allow_self_eq=True)."
        )

    q0_absent_static = (q_priv_0 is None) or bool(skip_stage1_privq)
    if q_priv_0 is None:
        if u_leaf is None:
            raise ValueError("_run_stage2_post_np: q_priv_0 and u_leaf cannot both be None")
        q0_f = np.zeros_like(np.asarray(u_leaf, dtype=np.float32), dtype=np.float32)
    else:
        q0_f = np.asarray(q_priv_0, dtype=np.float32)
    g_sz, k1_worlds, k_max = int(q0_f.shape[0]), int(q0_f.shape[1]), int(q0_f.shape[2])
    if g_sz == 0:
        z_i = np.zeros((0,), dtype=np.int32)
        z_b = np.zeros((0,), dtype=np.bool_)
        z_f = np.zeros((0,), dtype=np.float32)
        z_fk = np.zeros((0, k_max), dtype=np.float32)
        return {
            "best_action": z_i,
            "override": z_b,
            "override_mask": z_b,
            "guard_rejected": z_b,
            "dq_gain": z_f,
            "delta_jensen": z_f,
            "gamma": z_f,
            "z_crn": z_f,
            "q_completed": z_fk,
            "q_cand": z_f,
            "q_base": z_f,
            "sigma_star": z_fk,
            "w_surp": z_f,
        }

    neg_inf = np.float32(-1.0e30)
    lc = np.asarray(legal_counts, dtype=np.int32)
    k_ar = np.arange(k_max, dtype=np.int32)
    valid = k_ar[None, :] < lc[:, None]
    lg = np.asarray(actor_logits, dtype=np.float32)
    eq_f = lg if eq_logits is None else np.asarray(eq_logits, dtype=np.float32)
    w_f = np.asarray(w_norm, dtype=np.float32)

    if cert_bottom_mask is not None:
        raw_cb = np.asarray(cert_bottom_mask, dtype=np.bool_) & valid & (lc[:, None] >= 2)
        suppress_cb = raw_cb & np.any(valid & (~raw_cb), axis=-1, keepdims=True)
    else:
        suppress_cb = np.zeros((g_sz, k_max), dtype=np.bool_)
    act_ok = valid & (~suppress_cb)

    log_pi, pi = _masked_log_softmax_probs_np(lg, act_ok)
    prior_best = np.argmax(np.where(act_ok, lg, neg_inf), axis=-1).astype(np.int32)

    desc_np = None if desc_bk is None else np.asarray(desc_bk, dtype=np.int8)
    is_twin_ij: np.ndarray | None = None
    is_dup_twin: np.ndarray | None = None
    if desc_np is not None:
        kind = desc_np[:, :, DESC_COL_KIND].astype(np.int32)
        face = desc_np[:, :, DESC_COL_PRIMARY_FACE].astype(np.int32)
        red = desc_np[:, :, DESC_COL_PRIMARY_RED].astype(np.int32)
        opp_kind = ((kind[:, :, None] == KIND_DISCARD) & (kind[:, None, :] == KIND_TSUMOGIRI)) | (
            (kind[:, :, None] == KIND_TSUMOGIRI) & (kind[:, None, :] == KIND_DISCARD)
        )
        same_tile = (
            (face[:, :, None] >= 0)
            & (face[:, :, None] == face[:, None, :])
            & (red[:, :, None] == red[:, None, :])
        )
        is_twin_ij = act_ok[:, :, None] & act_ok[:, None, :] & opp_kind & same_tile
        other_beats = (lg[:, None, :] > lg[:, :, None]) | (
            (lg[:, None, :] == lg[:, :, None]) & (k_ar[None, None, :] < k_ar[None, :, None])
        )
        is_dup_twin = np.any(is_twin_ij & other_beats, axis=-1)
        act_canon = act_ok & (~is_dup_twin)

        def _merge_twins(arr_gk: np.ndarray) -> np.ndarray:
            assert is_twin_ij is not None and is_dup_twin is not None
            dup_match = is_twin_ij & act_canon[:, :, None] & is_dup_twin[:, None, :]
            has_dup = np.any(dup_match, axis=-1)
            dup_idx = np.argmax(dup_match.astype(np.int32), axis=-1)
            dup_lg = np.take_along_axis(arr_gk, dup_idx, axis=-1)
            safe_dup = np.where(has_dup, dup_lg, neg_inf)
            return np.where(has_dup, np.logaddexp(arr_gk, safe_dup), arr_gk).astype(np.float32)

        lg_merged = _merge_twins(lg)
        log_pi_c, pi_canon = _masked_log_softmax_probs_np(lg_merged, act_canon)
        if eq_logits is not None:
            log_eq_c, _ = _masked_log_softmax_probs_np(_merge_twins(eq_f), act_canon)
        else:
            log_eq_c = log_pi_c
    else:
        act_canon = act_ok
        log_pi_c, pi_canon = log_pi, pi
        log_eq_c = (
            _masked_log_softmax_probs_np(eq_f, act_canon)[0] if eq_logits is not None else log_pi_c
        )

    q_bar_0 = np.where(valid, np.einsum("gk,gka->ga", w_f, q0_f), np.float32(0.0)).astype(
        np.float32
    )
    has_worlds_s1 = np.sum(w_f, axis=-1) > np.float32(0.5)
    sum_w2_s1 = np.sum(w_f * w_f, axis=-1).astype(np.float32)

    use_mfmc_s1_var = False
    gamma_mfmc_ga = np.ones((g_sz, k_max), dtype=np.float32)

    if u_leaf is not None:
        u_leaf_f = np.asarray(u_leaf, dtype=np.float32)
        k2_worlds = int(u_leaf_f.shape[1])
        if k2_worlds > k1_worlds:
            raise ValueError(f"u_leaf K_2={k2_worlds} exceeds q_priv_0 K_1={k1_worlds}")
        if w_norm_s2 is not None:
            w_s2 = np.asarray(w_norm_s2, dtype=np.float32)
        elif k2_worlds == k1_worlds:
            w_s2 = w_f
        else:
            w_sub = w_f[:, :k2_worlds]
            ws = np.sum(w_sub, axis=-1, keepdims=True)
            w_s2 = np.where(
                ws > np.float32(1.0e-30),
                w_sub / np.maximum(ws, np.float32(1.0e-30)),
                np.float32(0.0),
            ).astype(np.float32)
        has_worlds = np.sum(w_s2, axis=-1) > np.float32(0.5)
        sum_w2 = np.sum(w_s2 * w_s2, axis=-1).astype(np.float32)
        n_ess = np.where(
            has_worlds & (sum_w2 > np.float32(1.0e-30)),
            np.float32(1.0) / np.maximum(sum_w2, np.float32(1.0e-30)),
            np.float32(0.0),
        ).astype(np.float32)

        in_s = (
            valid
            if shortlist_mask is None
            else (np.asarray(shortlist_mask, dtype=np.bool_) & valid)
        )
        q0_s2 = q0_f[:, :k2_worlds, :]
        q0_absent_g = (
            np.ones((g_sz,), dtype=np.bool_)
            if q0_absent_static
            else (
                np.max(np.abs(np.where(valid[:, None, :], q0_f, np.float32(0.0))), axis=(1, 2))
                <= np.float32(1.0e-12)
            )
        )
        q_base_3d = q0_s2 if q_1ply is None else np.asarray(q_1ply, dtype=np.float32)
        alpha_blend = min(max(float(stage2_rollout_blend), 0.0), 1.0)
        if alpha_blend < 1.0 and not q0_absent_static:
            a_f = np.float32(alpha_blend)
            u_blended = ((np.float32(1.0) - a_f) * q_base_3d + a_f * u_leaf_f).astype(np.float32)
            if leaf_latched is not None:
                u_leaf_eff = np.where(
                    np.asarray(leaf_latched, dtype=np.bool_), u_leaf_f, u_blended
                ).astype(np.float32)
            else:
                u_leaf_eff = u_blended
        else:
            u_leaf_eff = u_leaf_f

        is_nested_mfmc = (k1_worlds > k2_worlds) or (q_1ply is not None)
        g_hi_py = 0.0 if q0_absent_static else min(max(float(mfmc_gamma_max), 0.0), 1.0)
        g_lo_py = min(max(float(mfmc_gamma_min), 0.0), g_hi_py)
        g_lo = np.float32(g_lo_py)
        g_hi = np.float32(g_hi_py)
        g_mid = np.float32(0.5) * (g_lo + g_hi)
        if g_hi_py <= 0.0:
            gamma_mfmc_ga = np.zeros((g_sz, k_max), dtype=np.float32)
            q_w_cv = u_leaf_eff
            q_cv = np.einsum("gk,gka->ga", w_s2, u_leaf_eff).astype(np.float32)
        elif is_nested_mfmc:
            use_mfmc_s1_var = k1_worlds > k2_worlds
            if k2_worlds >= 4:
                k_ar2 = np.arange(k2_worlds, dtype=np.int32)
                k_valid2 = w_s2 > np.float32(0.0)
                m0 = (((k_ar2 & 1) == 0)[None, :] & k_valid2).astype(np.float32)
                m1 = (((k_ar2 & 1) == 1)[None, :] & k_valid2).astype(np.float32)

                def _split_gamma_np(h_mask: np.ndarray) -> np.ndarray:
                    wh = (w_s2 * h_mask).astype(np.float32)
                    wh_s = np.sum(wh, axis=-1, keepdims=True)
                    wn = np.where(
                        wh_s > np.float32(1.0e-30),
                        wh / np.maximum(wh_s, np.float32(1.0e-30)),
                        np.float32(0.0),
                    ).astype(np.float32)
                    mu_u = np.einsum("gk,gka->ga", wn, u_leaf_eff).astype(np.float32)
                    mu_q = np.einsum("gk,gka->ga", wn, q_base_3d).astype(np.float32)
                    du = u_leaf_eff - mu_u[:, None, :]
                    dq = q_base_3d - mu_q[:, None, :]
                    cov_uq = np.einsum("gk,gka->ga", wn, du * dq).astype(np.float32)
                    var_q = np.einsum("gk,gka->ga", wn, dq * dq).astype(np.float32)
                    raw_g = np.where(
                        (wh_s > np.float32(1.0e-12)) & (var_q > np.float32(1.0e-6)),
                        cov_uq / np.maximum(var_q, np.float32(1.0e-6)),
                        g_mid,
                    )
                    return np.clip(raw_g, g_lo, g_hi).astype(np.float32)

                g_for_h0 = _split_gamma_np(m1)
                g_for_h1 = _split_gamma_np(m0)
                gamma_gka = np.where(
                    ((k_ar2 & 1) == 0)[None, :, None],
                    g_for_h0[:, None, :],
                    g_for_h1[:, None, :],
                ).astype(np.float32)
            else:
                gamma_gka = np.full((g_sz, k2_worlds, k_max), g_mid, dtype=np.float32)
            gamma_mfmc_ga = np.einsum("gk,gka->ga", w_s2, gamma_gka).astype(np.float32)
            q_w_cv = (u_leaf_eff + gamma_gka * (q_bar_0[:, None, :] - q_base_3d)).astype(np.float32)
            q_cv = np.einsum("gk,gka->ga", w_s2, q_w_cv).astype(np.float32)
        else:
            cv_diff = (u_leaf_eff - q_base_3d).astype(np.float32)
            q_cv = (q_bar_0 + np.einsum("gk,gka->ga", w_s2, cv_diff)).astype(np.float32)
            q_w_cv = (q0_s2 + cv_diff).astype(np.float32)

        pi_s_r = np.where(in_s, pi_canon, np.float32(0.0))
        pi_s_z = np.sum(pi_s_r, axis=-1, keepdims=True)
        n_s = np.maximum(np.sum(in_s.astype(np.float32), axis=-1, keepdims=True), np.float32(1.0))
        pi_s_norm = np.where(
            pi_s_z > np.float32(1.0e-12),
            pi_s_r / np.maximum(pi_s_z, np.float32(1.0e-30)),
            np.float32(1.0) / n_s,
        )
        pi_s = np.where(in_s, pi_s_norm, np.float32(0.0)).astype(np.float32)
        v_s_bar = np.sum(pi_s * q_cv, axis=-1).astype(np.float32)
        d_anc = np.sum(pi_s * (q_cv - q_bar_0), axis=-1).astype(np.float32)
        v_num = (np.sum(pi_canon * q_bar_0, axis=-1) + n_ess * v_s_bar).astype(np.float32)
        v_mix = (v_num / (np.float32(1.0) + n_ess)).astype(np.float32)
        q_unr_s1 = np.minimum(q_bar_0 + d_anc[:, None], v_mix[:, None]).astype(np.float32)
        q_unr = np.where(q0_absent_g[:, None], v_s_bar[:, None], q_unr_s1).astype(np.float32)
        has_s = np.any(in_s, axis=-1, keepdims=True)
        q_completed = np.where(
            valid, np.where(has_s, np.where(in_s, q_cv, q_unr), q_bar_0), np.float32(0.0)
        ).astype(np.float32)
        u_bar_s2 = np.einsum("gk,gka->ga", w_s2, u_leaf_eff).astype(np.float32)
        q_w_in_s = (u_leaf_eff + (q_cv - u_bar_s2)[:, None, :]).astype(np.float32)
        v_s_w = np.sum(pi_s[:, None, :] * q_w_in_s, axis=-1, keepdims=True).astype(np.float32)
        q_w_unr_s1 = (q0_s2 + (q_completed - q_bar_0)[:, None, :]).astype(np.float32)
        q_w_unr = np.where(q0_absent_g[:, None, None], v_s_w, q_w_unr_s1).astype(np.float32)
        q_w_jensen = np.where(in_s[:, None, :], q_w_in_s, q_w_unr).astype(np.float32)
        q_w_pair = (
            q_w_jensen
            if (not is_nested_mfmc or g_hi_py <= 0.0)
            else np.where(in_s[:, None, :], q_w_cv, q_w_unr).astype(np.float32)
        )
        w_eff = w_s2
        k_eff = k2_worlds
    else:
        has_worlds = has_worlds_s1
        sum_w2 = sum_w2_s1
        n_ess = np.where(
            has_worlds & (sum_w2 > np.float32(1.0e-30)),
            np.float32(1.0) / np.maximum(sum_w2, np.float32(1.0e-30)),
            np.float32(0.0),
        ).astype(np.float32)
        q_completed, q_w_jensen, q_w_pair = q_bar_0, q0_f, q0_f
        w_eff = w_f
        k_eff = k1_worlds

    tau_g = np.broadcast_to(np.asarray(tau_opd, dtype=np.float32), (g_sz,)).astype(np.float32)
    beta_g = np.full((g_sz,), max(float(beta_eq), 0.0), dtype=np.float32)
    tb_g = np.maximum(tau_g + beta_g, np.float32(1.0e-6)).astype(np.float32)
    prior_mix = ((tau_g / tb_g)[:, None] * log_pi_c + (beta_g / tb_g)[:, None] * log_eq_c).astype(
        np.float32
    )

    q_bar_j = np.einsum("gk,gka->ga", w_eff, q_w_jensen).astype(np.float32)
    v_god = _soft_value_star_np(q_bar_j, prior_mix, act_canon, tb_g[:, None])
    v_pw = _soft_value_star_np(
        q_w_jensen, prior_mix[:, None], act_canon[:, None], tb_g[:, None, None]
    )
    v_clair = np.where(has_worlds, np.einsum("gk,gk->g", w_eff, v_pw), v_god).astype(np.float32)
    delta_jensen = np.where(has_worlds, v_clair - v_god, np.float32(0.0)).astype(np.float32)

    q_best = np.argmax(np.where(act_canon, q_completed, neg_inf), axis=-1).astype(np.int32)
    not_best = act_canon & (k_ar[None, :] != q_best[:, None])
    second_best = np.argmax(np.where(not_best, q_completed, neg_inf), axis=-1).astype(np.int32)
    has_sec = np.any(not_best, axis=-1)
    ref_idx = np.where(q_best != prior_best, prior_best, np.where(has_sec, second_best, q_best))

    rows_g = np.arange(g_sz, dtype=np.int32)
    g_ar = rows_g[:, None]
    k_ar_eff = np.arange(k_eff, dtype=np.int32)[None, :]
    epi_var = np.float32(max(float(sigma_epi), 0.0) ** 2)

    def _pair_mu_se_np(
        idx_a: np.ndarray, idx_b: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        d_ab = (
            q_w_pair[g_ar, k_ar_eff, idx_a[:, None]] - q_w_pair[g_ar, k_ar_eff, idx_b[:, None]]
        ).astype(np.float32)
        mu_ab, var_ab = _weighted_pair_var_np(d_ab, w_eff, sum_w2)
        if use_mfmc_s1_var:
            k_ar1 = np.arange(k1_worlds, dtype=np.int32)[None, :]
            ga_pair = np.float32(0.5) * (
                gamma_mfmc_ga[rows_g, idx_a] + gamma_mfmc_ga[rows_g, idx_b]
            )
            d_s1 = (q0_f[g_ar, k_ar1, idx_a[:, None]] - q0_f[g_ar, k_ar1, idx_b[:, None]]).astype(
                np.float32
            )
            _, var_s1 = _weighted_pair_var_np(d_s1, w_f, sum_w2_s1)
            var_ab = (var_ab + (ga_pair * ga_pair) * var_s1).astype(np.float32)
        se_eff = np.sqrt(np.maximum(var_ab, np.float32(0.0)) + epi_var).astype(np.float32)
        return mu_ab, se_eff, d_ab

    mu_d, se_d, _ = _pair_mu_se_np(q_best, ref_idx)
    z_raw = np.clip(
        mu_d / np.maximum(se_d, np.float32(1.0e-4)), np.float32(-50.0), np.float32(50.0)
    )
    z_crn = np.where(
        has_worlds & (lc >= 2) & (n_ess > np.float32(1.0)) & has_sec, z_raw, np.float32(0.0)
    ).astype(np.float32)

    valid_ok = (np.asarray(valid_frac, dtype=np.float32) >= np.float32(valid_min_frac)).astype(
        np.float32
    )
    ess_ok = (np.asarray(ess_ratio, dtype=np.float32) >= np.float32(ess_min_ratio)).astype(
        np.float32
    )
    j_exc = np.maximum(
        np.float32(0.0), np.maximum(delta_jensen, np.float32(0.0)) - np.float32(jensen_thresh)
    )
    j_pen = np.exp(-j_exc / np.float32(max(float(jensen_scale), 1.0e-6))).astype(np.float32)
    z2 = (np.maximum(z_crn, np.float32(0.0)) ** 2).astype(np.float32)
    z0_f = float(welch_z0)
    z_gate = (
        np.ones_like(z2, dtype=np.float32)
        if (bool(sparta_ev_mode) or z0_f <= 0.0)
        else (z2 / (z2 + np.float32(z0_f * z0_f))).astype(np.float32)
    )
    gamma_purif = (valid_ok * ess_ok * j_pen * z_gate).astype(np.float32)

    q_center = (q_completed - np.sum(pi_canon * q_completed, axis=-1, keepdims=True)).astype(
        np.float32
    )
    q_scaled = (((np.float32(c_q) * gamma_purif)[:, None] * q_center) / tb_g[:, None]).astype(
        np.float32
    )
    god_sc = np.where(act_canon, prior_mix + q_scaled, neg_inf).astype(np.float32)
    log_sig_dedup, sigma_dedup = _masked_log_softmax_probs_np(god_sc, act_canon)

    if is_twin_ij is not None and is_dup_twin is not None:
        canon_match = is_twin_ij & act_canon[:, None, :]
        has_canon_twin = np.any(canon_match, axis=-1)
        canon_twin_idx = np.argmax(canon_match.astype(np.int32), axis=-1)
        canon_of_slot = np.where(is_dup_twin & has_canon_twin, canon_twin_idx, k_ar[None, :])
        delta_c = np.where(act_canon, log_sig_dedup - log_pi_c, np.float32(0.0))
        delta_slot = np.take_along_axis(delta_c, canon_of_slot, axis=-1)
        _, sigma_star = _masked_log_softmax_probs_np(log_pi + delta_slot, act_ok)
    else:
        sigma_star = sigma_dedup

    cert_top_fired = np.zeros((g_sz,), dtype=np.bool_)
    if cert_top_mask is not None:
        ct_ok = np.asarray(cert_top_mask, dtype=np.bool_) & valid
        cert_top_fired = np.any(ct_ok, axis=-1)
        ct_idx = np.argmax(ct_ok.astype(np.int32), axis=-1)
        ct_oh = (k_ar[None, :] == ct_idx[:, None]).astype(np.float32)
        sigma_star = np.where(cert_top_fired[:, None], ct_oh, sigma_star).astype(np.float32)
        sigma_dedup = np.where(cert_top_fired[:, None], ct_oh, sigma_dedup).astype(np.float32)

    raw_best_god = np.argmax(
        np.where(act_canon | cert_top_fired[:, None], sigma_dedup, np.float32(-1.0)), axis=-1
    ).astype(np.int32)
    has_q_signal = np.any(act_canon & (np.abs(q_scaled) > np.float32(1.0e-7)), axis=-1)
    best_god = np.where(has_q_signal | cert_top_fired, raw_best_god, prior_best).astype(np.int32)

    is_nonrule_ov = (lc >= 2) & (best_god != prior_best) & (~cert_top_fired)
    safety_guard_on = bool(enable_safety_guard) and bool(use_safety_guard)
    if safety_guard_on and bool(sparta_ev_mode):
        q_cand_g = q_completed[rows_g, best_god]
        q_pri_g = q_completed[rows_g, prior_best]
        dq_gain_cand = (q_cand_g - q_pri_g).astype(np.float32)
        dq_thr = (
            np.where(
                np.asarray(is_tactical_high, dtype=np.bool_),
                np.float32(sparta_dq_min_tactical),
                np.float32(sparta_dq_min),
            )
            if is_tactical_high is not None
            else np.full((g_sz,), np.float32(sparta_dq_min), dtype=np.float32)
        )
        ok_ev = dq_gain_cand >= dq_thr
        pi_cand = pi_canon[rows_g, best_god]
        if desc_np is not None:
            cand_kind = desc_np[rows_g, best_god, DESC_COL_KIND].astype(np.int32)
            is_kan = (cand_kind == KIND_ANKAN) | (cand_kind == KIND_KAKAN)
            cand_is_disc = (
                (cand_kind == KIND_DISCARD)
                | (cand_kind == KIND_TSUMOGIRI)
                | (cand_kind == KIND_RIICHI_DISCARD)
            )
        else:
            is_kan = np.zeros((g_sz,), dtype=np.bool_)
            cand_is_disc = np.ones((g_sz,), dtype=np.bool_)
        if is_sashikomi is not None:
            sash_arr = np.asarray(is_sashikomi, dtype=np.bool_)
            cand_is_sash = sash_arr[rows_g, best_god] if sash_arr.ndim == 2 else sash_arr
        else:
            cand_is_sash = np.zeros((g_sz,), dtype=np.bool_)
        if float(sparta_z_min) > 0.0 or float(sparta_risky_di_z_min) > 0.0:
            mu_ov, se_ov, _ = _pair_mu_se_np(best_god, prior_best)
            z_ov_raw = np.clip(
                mu_ov / np.maximum(se_ov, np.float32(1.0e-4)),
                np.float32(-50.0),
                np.float32(50.0),
            )
            z_ov = np.where(
                has_worlds & (lc >= 2) & (n_ess > np.float32(1.0)), z_ov_raw, np.float32(0.0)
            ).astype(np.float32)
        else:
            z_ov = z_crn
        if dealin_probs_bk is not None:
            di_bk_f = np.asarray(dealin_probs_bk, dtype=np.float32)
            di_cand = di_bk_f[rows_g, best_god]
            di_pri = di_bk_f[rows_g, prior_best]
            strong_di_drop = cand_is_disc & ((di_pri - di_cand) >= np.float32(di_drop_exempt_delta))
            di_risk_thr = (
                np.where(
                    np.asarray(hero_top2_south, dtype=np.bool_),
                    np.float32(0.01),
                    np.float32(0.02),
                )
                if hero_top2_south is not None
                else np.full((g_sz,), np.float32(0.02), dtype=np.float32)
            )
            risky_disc = cand_is_disc & (di_cand > di_pri + di_risk_thr)
            risky_dq_thr = (
                np.maximum(np.float32(2.0) * dq_thr, np.float32(sparta_risky_di_dq_min))
                if float(sparta_risky_di_dq_min) > 0.0
                else np.float32(2.0) * dq_thr
            )
            ok_di_ev = dq_gain_cand >= risky_dq_thr
            if float(sparta_risky_di_z_min) > 0.0:
                ok_di_ev = ok_di_ev & (z_ov >= np.float32(sparta_risky_di_z_min))
            ok_di = (~risky_disc) | ok_di_ev
        else:
            strong_di_drop = np.zeros((g_sz,), dtype=np.bool_)
            ok_di = np.ones((g_sz,), dtype=np.bool_)
        pi_floor_exempt = cand_is_sash | strong_di_drop
        eff_min_pi = np.where(
            pi_floor_exempt,
            np.minimum(np.float32(guard_min_pi), np.float32(guard_exempt_min_pi)),
            np.float32(guard_min_pi),
        )
        ok_pi = pi_cand >= eff_min_pi
        ok_kan = (~is_kan) | (
            (pi_cand >= np.float32(guard_kan_min_pi)) & (dq_gain_cand >= np.float32(2.0) * dq_thr)
        )
        ok_z = (
            (z_ov >= np.float32(sparta_z_min)) | strong_di_drop
            if float(sparta_z_min) > 0.0
            else np.ones((g_sz,), dtype=np.bool_)
        )
        ov_allowed = ok_ev & ok_pi & ok_kan & ok_di & ok_z & (gamma_purif > np.float32(0.0))
        best_idx = np.where(is_nonrule_ov & (~ov_allowed), prior_best, best_god).astype(np.int32)
    elif safety_guard_on and z0_f > 0.0:
        mu_ov, se_ov, d_ov = _pair_mu_se_np(best_god, prior_best)
        z_ov = np.clip(
            mu_ov / np.maximum(se_ov, np.float32(1.0e-4)), np.float32(-50.0), np.float32(50.0)
        )
        if use_split_half_guard and k_eff >= 2:
            k_valid_e = w_eff > np.float32(0.0)
            m0_e = (((k_ar_eff & 1) == 0) & k_valid_e).astype(np.float32)
            m1_e = (((k_ar_eff & 1) == 1) & k_valid_e).astype(np.float32)
            w0_s = np.sum(w_eff * m0_e, axis=-1)
            w1_s = np.sum(w_eff * m1_e, axis=-1)
            mu_h0 = np.sum(w_eff * m0_e * d_ov, axis=-1) / np.maximum(w0_s, np.float32(1.0e-30))
            mu_h1 = np.sum(w_eff * m1_e * d_ov, axis=-1) / np.maximum(w1_s, np.float32(1.0e-30))
            split_ok = np.where(
                (w0_s > np.float32(1.0e-12)) & (w1_s > np.float32(1.0e-12)),
                (mu_h0 > np.float32(0.0)) & (mu_h1 > np.float32(0.0)),
                mu_ov > np.float32(0.0),
            )
        elif use_split_half_guard:
            split_ok = mu_ov > np.float32(0.0)
        else:
            split_ok = np.ones((g_sz,), dtype=np.bool_)
        pi_cand = pi_canon[rows_g, best_god]
        pi_pri = pi_canon[rows_g, prior_best]
        if desc_np is not None:
            cand_kind = desc_np[rows_g, best_god, DESC_COL_KIND].astype(np.int32)
            is_kan = (cand_kind == KIND_ANKAN) | (cand_kind == KIND_KAKAN)
            cand_is_disc = (
                (cand_kind == KIND_DISCARD)
                | (cand_kind == KIND_TSUMOGIRI)
                | (cand_kind == KIND_RIICHI_DISCARD)
            )
        else:
            is_kan = np.zeros((g_sz,), dtype=np.bool_)
            cand_is_disc = np.ones((g_sz,), dtype=np.bool_)
        if is_sashikomi is not None:
            sash_arr = np.asarray(is_sashikomi, dtype=np.bool_)
            cand_is_sash = sash_arr[rows_g, best_god] if sash_arr.ndim == 2 else sash_arr
        else:
            cand_is_sash = np.zeros((g_sz,), dtype=np.bool_)
        if dealin_probs_bk is not None:
            di_bk_f = np.asarray(dealin_probs_bk, dtype=np.float32)
            di_cand = di_bk_f[rows_g, best_god]
            di_pri = di_bk_f[rows_g, prior_best]
            strong_di_drop = cand_is_disc & ((di_pri - di_cand) >= np.float32(di_drop_exempt_delta))
        else:
            di_cand = None
            di_pri = None
            strong_di_drop = np.zeros((g_sz,), dtype=np.bool_)
        pi_floor_exempt = cand_is_sash | strong_di_drop
        eff_min_pi = np.where(
            pi_floor_exempt,
            np.minimum(np.float32(guard_min_pi), np.float32(guard_exempt_min_pi)),
            np.float32(guard_min_pi),
        )
        ok_z = z_ov >= np.float32(guard_z_min)
        ok_pi = pi_cand >= eff_min_pi
        ok_kan = (~is_kan) | (
            (pi_cand >= np.float32(guard_kan_min_pi)) & (z_ov >= np.float32(guard_kan_z_min))
        )
        ok_bp = (pi_pri <= np.float32(guard_blueprint_veto_pi)) | (
            z_ov >= np.float32(guard_blueprint_veto_z)
        )
        ov_allowed = ok_z & ok_pi & ok_kan & ok_bp & split_ok
        if (
            di_cand is not None
            and di_pri is not None
            and hero_top2_south is not None
            and float(di_guard_z_min) > 0.0
        ):
            risky_push = np.asarray(hero_top2_south, dtype=np.bool_) & (
                (di_cand - di_pri) > np.float32(di_guard_delta)
            )
            di_guard_ok = (~risky_push) | (z_ov >= np.float32(di_guard_z_min))
            ov_allowed = ov_allowed & di_guard_ok
        best_idx = np.where(is_nonrule_ov & (~ov_allowed), prior_best, best_god).astype(np.int32)
    else:
        best_idx = best_god

    guard_rejected = (is_nonrule_ov & (best_idx == prior_best)).astype(np.bool_)
    override_mask = ((lc >= 2) & (best_idx != prior_best)).astype(np.bool_)
    sigma_star = np.where(guard_rejected[:, None], pi, sigma_star).astype(np.float32)
    dq_gain = (q_completed[rows_g, best_idx] - q_completed[rows_g, prior_best]).astype(np.float32)

    sig_pos = act_ok & (sigma_star > np.float32(0.0))
    log_sig = np.log(np.where(sig_pos, sigma_star, np.float32(1.0)))
    kl_surp = np.maximum(
        np.sum(np.where(sig_pos, sigma_star * (log_sig - log_pi), np.float32(0.0)), axis=-1),
        np.float32(0.0),
    )
    w_raw = np.float32(surp_floor) + np.float32(1.0 - surp_floor) * (kl_surp / np.float32(0.15))
    w_surp = np.where(
        (lc >= 2) & (~guard_rejected),
        np.clip(w_raw, np.float32(surp_floor), np.float32(surp_cap)),
        np.float32(0.0),
    ).astype(np.float32)

    if int(obscuro_k) > 0:
        sig_s2 = _purify_hard_topk_support_np(
            sigma_star, q_completed, lc, top_k=int(obscuro_k), min_prob=float(obscuro_min_p)
        )
        best_obs = np.argmax(np.where(valid, sig_s2, np.float32(-1.0)), axis=-1).astype(np.int32)
        best_action = np.where(override_mask, best_obs, best_idx).astype(np.int32)
    else:
        best_action = best_idx

    return {
        "best_action": best_action,
        "override": override_mask,
        "override_mask": override_mask,
        "guard_rejected": guard_rejected,
        "dq_gain": dq_gain,
        "delta_jensen": delta_jensen,
        "gamma": gamma_purif,
        "z_crn": z_crn,
        "q_completed": q_completed,
        "q_cand": q_completed[rows_g, best_action].astype(np.float32),
        "q_base": q_completed[rows_g, prior_best].astype(np.float32),
        "sigma_star": sigma_star,
        "w_surp": w_surp,
    }


@functools.lru_cache(maxsize=1)
def _get_search_jits() -> tuple[Any, Any, Any, Any]:
    """Lazily compile & cache static-shape TPU JITs for gather, Stage-1 post, and Stage-2 post."""
    import jax
    import jax.numpy as jnp
    from hydra3_tpu.search_opd_tpu import (
        compute_ess_bayes_weights,
        compute_purified_search_target,
        purify_hard_topk_support,
        select_stage2_escalation,
    )

    @jax.jit
    def _gather_enc_jit(enc_all: jax.Array, w_ids: jax.Array) -> jax.Array:
        return enc_all[w_ids]

    @jax.jit
    def _gather_enc_and_b2w_jit(
        enc_all: jax.Array, b2w_all: jax.Array, w_ids: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return enc_all[w_ids], b2w_all[w_ids]

    @functools.partial(
        jax.jit,
        static_argnames=(
            "target_ess_ratio",
            "bypass_ess_temper",
            "tau",
            "oorasu_tau",
            "margin_delta",
            "dedup_margin_gate",
            "s1_disagree_z_min",
            "beta_mag",
            "c_q",
            "sigma_epi",
            "welch_z0",
            "do_stage2_esc",
            "obscuro_k",
            "obscuro_min_p",
            "allow_self_eq",
            "enable_safety_guard",
            "use_split_half_guard",
            "guard_z_min",
            "guard_min_pi",
            "guard_kan_min_pi",
            "guard_kan_z_min",
            "guard_blueprint_veto_pi",
            "guard_blueprint_veto_z",
            "sparta_ev_mode",
            "sparta_dq_min",
            "sparta_dq_min_tactical",
            "sparta_z_min",
            "sparta_risky_di_dq_min",
            "sparta_risky_di_z_min",
        ),
    )
    def _stage1_post_jit(
        q_priv: jax.Array,
        log_lik_delta: jax.Array,
        world_valid: jax.Array,
        lg_w: jax.Array,
        eq_lg_w: jax.Array | None,
        lc_w: jax.Array,
        desc_w: jax.Array,
        cb_w: jax.Array,
        ct_w: jax.Array,
        rii_w: jax.Array,
        oo_w: jax.Array,
        is_tactical_high_w: jax.Array | None = None,
        *,
        target_ess_ratio: float,
        bypass_ess_temper: bool = False,
        tau: float,
        oorasu_tau: float,
        margin_delta: float,
        dedup_margin_gate: float | None,
        s1_disagree_z_min: float = 0.0,
        beta_mag: float,
        c_q: float,
        sigma_epi: float,
        welch_z0: float,
        do_stage2_esc: bool,
        obscuro_k: int,
        obscuro_min_p: float,
        allow_self_eq: bool,
        enable_safety_guard: bool,
        use_split_half_guard: bool = True,
        guard_z_min: float = 1.50,
        guard_min_pi: float = 0.08,
        guard_kan_min_pi: float = 0.30,
        guard_kan_z_min: float = 2.00,
        guard_blueprint_veto_pi: float = 0.85,
        guard_blueprint_veto_z: float = 2.20,
        sparta_ev_mode: bool = False,
        sparta_dq_min: float = 0.015,
        sparta_dq_min_tactical: float = 0.010,
        sparta_z_min: float = 0.0,
        sparta_risky_di_dq_min: float = 0.0,
        sparta_risky_di_z_min: float = 0.0,
    ) -> tuple[
        tuple[
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
        ],
        tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ]:
        q_priv_f = q_priv.astype(jnp.float32)
        w_norm, ess_j, vfrac_j = compute_ess_bayes_weights(
            log_lik_delta.astype(jnp.float32),
            world_valid,
            target_ess_ratio,
            bypass_ess_temper=bypass_ess_temper,
        )
        q_bar_0 = jnp.einsum("gk,gka->ga", w_norm, q_priv_f)
        tau_w = jnp.where(oo_w, jnp.float32(oorasu_tau), jnp.float32(tau))
        if do_stage2_esc:
            esc_w = select_stage2_escalation(
                lg_w,
                q_bar_0,
                lc_w,
                rii_w,
                oo_w,
                tau,
                margin_delta,
                desc_bk=desc_w,
                dedup_margin_gate=dedup_margin_gate,
                s1_disagree_z_min=s1_disagree_z_min,
                q_priv_0=q_priv_f,
                w_norm=w_norm,
                sigma_epi=sigma_epi,
            )
        else:
            esc_w = jnp.zeros((lg_w.shape[0],), dtype=jnp.bool_)
        s1 = compute_purified_search_target(
            lg_w,
            lc_w,
            q_priv_f,
            w_norm,
            ess_j,
            vfrac_j,
            eq_logits=eq_lg_w,
            cert_bottom_mask=cb_w,
            cert_top_mask=ct_w,
            desc_bk=desc_w,
            tau_opd=tau_w,
            beta_eq=beta_mag,
            c_q=c_q,
            sigma_epi=sigma_epi,
            welch_z0=welch_z0,
            allow_self_eq=allow_self_eq,
            enable_safety_guard=enable_safety_guard,
            use_split_half_guard=use_split_half_guard,
            guard_z_min=guard_z_min,
            guard_min_pi=guard_min_pi,
            guard_kan_min_pi=guard_kan_min_pi,
            guard_kan_z_min=guard_kan_z_min,
            guard_blueprint_veto_pi=guard_blueprint_veto_pi,
            guard_blueprint_veto_z=guard_blueprint_veto_z,
            sparta_ev_mode=sparta_ev_mode,
            sparta_dq_min=sparta_dq_min,
            sparta_dq_min_tactical=sparta_dq_min_tactical,
            sparta_z_min=sparta_z_min,
            sparta_risky_di_dq_min=sparta_risky_di_dq_min,
            sparta_risky_di_z_min=sparta_risky_di_z_min,
            is_tactical_high=is_tactical_high_w,
        )
        if obscuro_k > 0:
            sig_s1 = purify_hard_topk_support(
                s1.sigma_star, s1.q_completed, lc_w, top_k=obscuro_k, min_prob=obscuro_min_p
            )
            v_w = jnp.arange(sig_s1.shape[-1], dtype=jnp.int32)[None, :] < lc_w[:, None]
            best_obs = jnp.argmax(jnp.where(v_w, sig_s1, jnp.float32(-1.0)), axis=-1).astype(
                jnp.int32
            )
            ov_w = s1.override_mask.astype(jnp.bool_)
            best_w = jnp.where(ov_w, best_obs, s1.best_idx.astype(jnp.int32))
        else:
            best_w = s1.best_idx.astype(jnp.int32)
            ov_w = s1.override_mask.astype(jnp.bool_)
        host_bundle = (
            best_w,
            ov_w,
            esc_w.astype(jnp.bool_),
            s1.delta_jensen.astype(jnp.float32),
            s1.gamma_purif.astype(jnp.float32),
            ess_j.astype(jnp.float32),
            q_bar_0.astype(jnp.float32),
            s1.z_crn.astype(jnp.float32),
        )
        dev_state = (w_norm, ess_j, vfrac_j, tau_w)
        return host_bundle, dev_state

    @functools.partial(
        jax.jit,
        static_argnames=(
            "beta_mag",
            "c_q",
            "sigma_epi",
            "welch_z0",
            "obscuro_k",
            "obscuro_min_p",
            "stage2_rollout_blend",
            "mfmc_gamma_max",
            "allow_self_eq",
            "enable_safety_guard",
            "use_split_half_guard",
            "guard_z_min",
            "guard_min_pi",
            "guard_kan_min_pi",
            "guard_kan_z_min",
            "guard_blueprint_veto_pi",
            "guard_blueprint_veto_z",
            "di_guard_delta",
            "di_guard_z_min",
            "sparta_ev_mode",
            "sparta_dq_min",
            "sparta_dq_min_tactical",
            "sparta_z_min",
            "sparta_risky_di_dq_min",
            "sparta_risky_di_z_min",
            "skip_stage1_privq",
            "return_extra",
        ),
    )
    def _stage2_post_jit(
        esc_pad: jax.Array,
        lg_w: jax.Array,
        eq_lg_w: jax.Array | None,
        lc_w: jax.Array,
        desc_w: jax.Array,
        q_priv: jax.Array,
        w_norm: jax.Array,
        ess_j: jax.Array,
        vfrac_j: jax.Array,
        cb_w: jax.Array,
        ct_w: jax.Array,
        tau_w: jax.Array,
        sl_m_pad: jax.Array,
        u_leaf_pad: jax.Array,
        leaf_latched_pad: jax.Array | None,
        ct_raw_pad: jax.Array | None,
        q1_raw_pad: jax.Array | None,
        dealin_bk_pad: jax.Array | None = None,
        hero_top2_south_pad: jax.Array | None = None,
        sashikomi_mask_pad: jax.Array | None = None,
        is_tactical_high_pad: jax.Array | None = None,
        *,
        beta_mag: float,
        c_q: float,
        sigma_epi: float,
        welch_z0: float,
        obscuro_k: int,
        obscuro_min_p: float,
        stage2_rollout_blend: float = 1.00,
        mfmc_gamma_max: float = 0.90,
        allow_self_eq: bool = False,
        enable_safety_guard: bool = True,
        use_split_half_guard: bool = True,
        guard_z_min: float = 1.50,
        guard_min_pi: float = 0.08,
        guard_kan_min_pi: float = 0.30,
        guard_kan_z_min: float = 2.00,
        guard_blueprint_veto_pi: float = 0.85,
        guard_blueprint_veto_z: float = 2.20,
        di_guard_delta: float = 0.015,
        di_guard_z_min: float = 2.00,
        sparta_ev_mode: bool = False,
        sparta_dq_min: float = 0.015,
        sparta_dq_min_tactical: float = 0.010,
        sparta_z_min: float = 0.0,
        sparta_risky_di_dq_min: float = 0.0,
        sparta_risky_di_z_min: float = 0.0,
        skip_stage1_privq: bool = False,
        return_extra: bool = False,
    ) -> tuple[jax.Array, ...]:
        lg_s2 = lg_w[esc_pad]
        eq_s2 = None if eq_lg_w is None else eq_lg_w[esc_pad]
        lc_s2 = lc_w[esc_pad]
        desc_s2 = desc_w[esc_pad]
        q_priv_s2 = q_priv.astype(jnp.float32)[esc_pad]
        w_norm_s2 = w_norm[esc_pad]
        ess_s2 = ess_j[esc_pad]
        vfrac_s2 = vfrac_j[esc_pad]
        cb_s2 = cb_w[esc_pad]
        ct_s2 = ct_w[esc_pad] if ct_raw_pad is None else (ct_w[esc_pad] | ct_raw_pad)
        tau_s2 = tau_w[esc_pad]
        k2_w = int(u_leaf_pad.shape[1])
        q1_s2 = (
            q_priv_s2[:, :k2_w, :]
            if (
                q1_raw_pad is None
                and (int(q_priv_s2.shape[1]) > k2_w or float(mfmc_gamma_max) <= 0.0)
            )
            else q1_raw_pad
        )
        s2 = compute_purified_search_target(
            lg_s2,
            lc_s2,
            q_priv_s2,
            w_norm_s2,
            ess_s2,
            vfrac_s2,
            shortlist_mask=sl_m_pad,
            u_leaf=u_leaf_pad,
            q_1ply=q1_s2,
            eq_logits=eq_s2,
            cert_bottom_mask=cb_s2,
            cert_top_mask=ct_s2,
            desc_bk=desc_s2,
            leaf_latched=leaf_latched_pad,
            dealin_probs_bk=dealin_bk_pad,
            hero_top2_south=hero_top2_south_pad,
            is_sashikomi=sashikomi_mask_pad,
            is_tactical_high=is_tactical_high_pad,
            tau_opd=tau_s2,
            beta_eq=beta_mag,
            c_q=c_q,
            sigma_epi=sigma_epi,
            welch_z0=welch_z0,
            stage2_rollout_blend=stage2_rollout_blend,
            mfmc_gamma_min=min(0.60, float(mfmc_gamma_max)),
            mfmc_gamma_max=float(mfmc_gamma_max),
            allow_self_eq=allow_self_eq,
            enable_safety_guard=enable_safety_guard,
            use_split_half_guard=use_split_half_guard,
            guard_z_min=guard_z_min,
            guard_min_pi=guard_min_pi,
            guard_kan_min_pi=guard_kan_min_pi,
            guard_kan_z_min=guard_kan_z_min,
            guard_blueprint_veto_pi=guard_blueprint_veto_pi,
            guard_blueprint_veto_z=guard_blueprint_veto_z,
            di_guard_delta=di_guard_delta,
            di_guard_z_min=di_guard_z_min,
            sparta_ev_mode=sparta_ev_mode,
            sparta_dq_min=sparta_dq_min,
            sparta_dq_min_tactical=sparta_dq_min_tactical,
            sparta_z_min=sparta_z_min,
            sparta_risky_di_dq_min=sparta_risky_di_dq_min,
            sparta_risky_di_z_min=sparta_risky_di_z_min,
            skip_stage1_privq=skip_stage1_privq,
        )
        if obscuro_k > 0:
            sig_s2 = purify_hard_topk_support(
                s2.sigma_star, s2.q_completed, lc_s2, top_k=obscuro_k, min_prob=obscuro_min_p
            )
            v_s2 = jnp.arange(sig_s2.shape[-1], dtype=jnp.int32)[None, :] < lc_s2[:, None]
            best_obs = jnp.argmax(jnp.where(v_s2, sig_s2, jnp.float32(-1.0)), axis=-1).astype(
                jnp.int32
            )
            ov_s2 = s2.override_mask.astype(jnp.bool_)
            best_s2 = jnp.where(ov_s2, best_obs, s2.best_idx.astype(jnp.int32))
        else:
            best_s2 = s2.best_idx.astype(jnp.int32)
            ov_s2 = s2.override_mask.astype(jnp.bool_)
        base_out = (
            best_s2,
            ov_s2,
            s2.delta_jensen.astype(jnp.float32),
            s2.gamma_purif.astype(jnp.float32),
            s2.z_crn.astype(jnp.float32),
            s2.q_completed.astype(jnp.float32),
        )
        if return_extra:
            return (
                *base_out,
                s2.sigma_star.astype(jnp.float32),
                s2.dq_gain.astype(jnp.float32),
            )
        return base_out

    return _gather_enc_jit, _gather_enc_and_b2w_jit, _stage1_post_jit, _stage2_post_jit


_OPP_TYPE_TO_EXT: dict[str, str] = {
    "mortal0308": "mortal0308",
    "epsilon760": "epsilon760",
    "hydra711": "v71",
    "v71": "v71",
    "v72": "v72",
}


@dataclass(frozen=True)
class SearchEvalConfig:
    """Configuration for Design-C 2-stage mega-batched TPU search evaluation."""

    search_mode: SearchMode = "design_c_2stage"
    cand_ckpt: str = ""
    cand_arch: str = "auto"
    cand_rec_loops: int = 0
    s2_rollout_rec_loops: int = 0
    loop_kl_exit_thr: float = 0.0
    privq_ckpt: str = ""
    privq_arch: str = "auto"
    eq_ckpt: str = ""
    eq_arch: str = ""
    allow_self_eq: bool = False
    allow_stage1_override: bool = False
    rollout_style_ckpts: str = ""
    rollout_style_arch: str = ""
    rollout_style_mode: str = "root"
    rollout_style_all_seats: bool = False
    bnet_ckpt: str = ""
    vgrp_ckpt: str = ""
    vpub_ckpt: str = ""
    infonce_rescorer_ckpt: str = ""
    k_prop: int = 0
    infonce_temp: float = 1.0
    infonce_unique_pps: bool = False
    infonce_min_ess_frac: float = 0.0
    opp_type: str = "mortal0308"
    opp_ckpt: str = ""
    opp_arch: str = "auto"
    opp_prec: str = "auto"
    opp_fp32: bool = False
    wire_version: int = 6
    opp_wire_version: int = 6
    tables_dir: str = "mahcu/assets"
    games: int = 8192
    cohort_batch: int = 1024
    seed: int = 91000
    bidirectional: bool = True
    indep_dir_seeds: bool = True
    use_aivat: bool = True
    utility_mode: str = "arena"
    uma_lambda: float = 8.5
    k1_worlds: int = 32
    k_worlds: int = 32
    shortlist_m: int = 4
    dynamic_shortlist_m: bool = True
    shortlist_slot3_min_pi: float = 0.08
    rollout_depth: int = 8
    oorasu_rollout_depth: int = 12
    wave_size: int = 2048
    c_q: float = 0.90
    tau: float = 0.035
    oorasu_tau: float = -1.0  # < 0 => equals tau (Round-2 calibrated default: 0.035)
    beta_mag: float = 0.010
    b2_logit_bias: float | None = None
    margin_thr: float = 1.15
    margin_delta: float = 0.013
    dedup_margin_gate: float = 0.65
    s1_disagree_z_min: float = 0.45
    stage2_rollout_blend: float = 1.00
    sigma_epi_s1: float = 0.008
    sigma_epi_s2: float = 0.006
    welch_z0: float = 0.85
    guard_z_min: float = 1.50
    guard_min_pi: float = 0.08
    guard_kan_min_pi: float = 0.30
    guard_kan_z_min: float = 2.00
    guard_blueprint_veto_pi: float = 0.85
    guard_blueprint_veto_z: float = 2.20
    di_guard_delta: float = 0.015
    di_guard_z_min: float = 2.00
    guard_mode: str = "welch_z"
    sparta_dq_min: float = 0.015
    sparta_dq_min_tactical: float = 0.010
    sparta_z_min: float = 0.0
    sparta_risky_di_dq_min: float = 0.0
    sparta_risky_di_z_min: float = 0.0
    tactical_only: bool = False
    tactical_contest_gate: bool = False
    skip_stage1_privq: bool = False
    open_leaf_mode: str = "privq"
    oracle_belief: bool = False
    rao_blackwell_ply0_dealin: bool = False
    compact_active_lanes: bool = True
    host_stage2_post: bool = True
    lw_exact_max: int = 0
    skip_safe_early_s2: bool = True
    enable_safety_guard: bool = True
    use_split_half_guard: bool = True
    enable_sashikomi_shortlist: bool = True
    enable_live_wall_le3_solver: bool = True
    target_ess_ratio: float = 0.45
    opd_defensive_anchor_frac: float = 0.15
    apply_cert_bottom_0ply: bool = True
    obscuro_topk: int = 0
    obscuro_min_prob: float = 0.05
    kernel_backend: str = "tier2"
    num_threads: int = 0
    max_ticks: int = 0
    json_out: str = ""
    dump_replays_out: str = ""
    dump_replays_games: int = 0
    dump_opd_shards_out: str = ""
    opd_shard_size: int = 8192
    profile_xprof_dir: str = ""

    def __post_init__(self) -> None:
        if str(self.search_mode) == "path_b":
            object.__setattr__(self, "search_mode", "design_c_2stage")
            object.__setattr__(self, "skip_stage1_privq", True)
            if str(self.open_leaf_mode) == "privq":
                object.__setattr__(self, "open_leaf_mode", "vpub_actor")

    @classmethod
    def from_namespace(cls, args: argparse.Namespace) -> SearchEvalConfig:
        return cls(**{f.name: getattr(args, f.name) for f in fields(cls) if hasattr(args, f.name)})

    def ext_opp_type(self) -> str:
        key = str(self.opp_type).strip().lower()
        if key not in _OPP_TYPE_TO_EXT:
            raise ValueError(f"Unsupported opp_type={self.opp_type!r}")
        return _OPP_TYPE_TO_EXT[key]

    def resolved_privq_arch(self) -> str:
        raw = str(self.privq_arch).strip()
        if raw:
            return raw
        return "tiny" if str(self.cand_arch).strip().lower() == "tiny" else "auto"

    def resolved_eq_arch(self) -> str:
        raw = str(self.eq_arch).strip()
        if raw:
            return raw
        return "tiny" if str(self.cand_arch).strip().lower() == "tiny" else "auto"

    def resolved_style_arch(self) -> str:
        raw = str(self.rollout_style_arch).strip()
        if raw:
            return raw
        return "tiny" if str(self.cand_arch).strip().lower() == "tiny" else "auto"

    def resolved_oorasu_tau(self) -> float:
        return float(self.tau) if float(self.oorasu_tau) < 0.0 else float(self.oorasu_tau)

    def resolved_k1_worlds(self) -> int:
        k1 = int(self.k1_worlds)
        return int(self.k_worlds) if k1 <= 0 else k1

    def resolved_dedup_margin_gate(self) -> float | None:
        v = float(self.dedup_margin_gate)
        return v if v > 0.0 else None

    def resolved_oorasu_rollout_depth(self) -> int:
        d_oo = int(self.oorasu_rollout_depth)
        return d_oo if d_oo > 0 else int(self.rollout_depth)

    def resolved_b2_logit_bias(
        self,
        *,
        hero_meta: Mapping[str, Any] | None = None,
        ic_meta: Mapping[str, Any] | None = None,
    ) -> float:
        if ic_meta is not None and "b2_logit_bias" in ic_meta:
            ic_bias = float(ic_meta["b2_logit_bias"])
            if not math.isfinite(ic_bias):
                raise ValueError(
                    f"Non-finite b2_logit_bias={ic_meta['b2_logit_bias']!r} in InfoNCE metadata"
                )
            if self.b2_logit_bias is not None:
                cli_bias = float(self.b2_logit_bias)
                if abs(cli_bias - ic_bias) > 1.0e-4:
                    raise ValueError(
                        f"Explicit --b2-logit-bias={cli_bias:.6f} conflicts with InfoNCE "
                        f"checkpoint metadata b2_logit_bias={ic_bias:.6f} "
                        f"(|diff|={abs(cli_bias - ic_bias):.6f} > 1e-4)"
                    )
                return cli_bias
            return ic_bias
        if self.b2_logit_bias is not None:
            return float(self.b2_logit_bias)
        if hero_meta is not None and "b2_pos_weight" in hero_meta:
            try:
                pw = float(hero_meta["b2_pos_weight"])
            except (TypeError, ValueError):
                pw = 0.0
            if math.isfinite(pw) and pw > 0.0:
                return -math.log(pw)
        return -math.log(4.0)

    def parsed_style_ckpts(self) -> list[str]:
        raw = str(self.rollout_style_ckpts or "").strip()
        if not raw:
            return []
        return [p.strip() for p in raw.split(",") if p.strip()]

    def validate(self) -> None:
        if self.search_mode not in ("0ply", "stage1_privq", "design_c_2stage"):
            raise ValueError(f"Unsupported search_mode={self.search_mode!r}")
        if self.search_mode == "stage1_privq" and not self.allow_stage1_override:
            raise ValueError(
                "search_mode='stage1_privq' raw standalone overrides are banned by default "
                "(lost -2.57..-5.44 PL120 across all taus). Pass --allow-stage1-override "
                "explicitly for ablation only."
            )
        needs_privq = self.search_mode != "0ply" and not (
            self.search_mode == "design_c_2stage"
            and bool(self.skip_stage1_privq)
            and self.open_leaf_mode in ("vpub_actor", "vgrp_only")
        )
        if not self.cand_ckpt or (needs_privq and not self.privq_ckpt):
            raise ValueError("--cand-ckpt (and --privq-ckpt when searching) required")
        self.ext_opp_type()
        if int(self.games) <= 0 or int(self.k_worlds) <= 0:
            raise ValueError("games and k_worlds must be positive")
        k1 = self.resolved_k1_worlds()
        if k1 < int(self.k_worlds):
            raise ValueError(f"k1_worlds={k1} must be >= k_worlds={self.k_worlds}")
        if int(self.wave_size) < k1 or (int(self.wave_size) % k1):
            raise ValueError(f"wave_size={self.wave_size} must be divisible by k1_worlds={k1}")
        if not (1 <= int(self.shortlist_m) <= 32) or int(self.rollout_depth) < 0:
            raise ValueError("shortlist_m must be in 1..32 and rollout_depth >= 0")
        if not (0.0 <= float(self.shortlist_slot3_min_pi) <= 1.0):
            raise ValueError("shortlist_slot3_min_pi must be in [0.0, 1.0]")
        if int(self.oorasu_rollout_depth) < 0:
            raise ValueError("oorasu_rollout_depth must be >= 0")
        if self.b2_logit_bias is not None and not math.isfinite(float(self.b2_logit_bias)):
            raise ValueError("b2_logit_bias must be finite")
        if float(self.c_q) <= 0.0:
            raise ValueError("c_q must be positive")
        if float(self.tau) < 0.0 or float(self.beta_mag) < 0.0:
            raise ValueError("tau and beta_mag must be non-negative")
        if int(self.wire_version) not in (6, 7):
            raise ValueError(f"wire_version must be 6 or 7, got {self.wire_version}")
        if int(self.opp_wire_version) not in (6, 7):
            raise ValueError(f"opp_wire_version must be 6 or 7, got {self.opp_wire_version}")
        if not (0.0 < float(self.stage2_rollout_blend) <= 1.0):
            raise ValueError("stage2_rollout_blend must be in (0.0, 1.0]")
        if not (0.0 <= float(self.opd_defensive_anchor_frac) < 1.0):
            raise ValueError("opd_defensive_anchor_frac must be in [0.0, 1.0)")
        if int(self.obscuro_topk) < 0 or not (0.0 <= float(self.obscuro_min_prob) <= 1.0):
            raise ValueError("obscuro_topk must be >= 0 and obscuro_min_prob in [0.0, 1.0]")
        if float(self.s1_disagree_z_min) < 0.0:
            raise ValueError("s1_disagree_z_min must be >= 0.0")
        if int(self.lw_exact_max) < -1 or int(self.lw_exact_max) > 3:
            raise ValueError("lw_exact_max must be in [-1, 3]")
        if (
            float(self.guard_z_min) < 0.0
            or not (0.0 <= float(self.guard_min_pi) <= 1.0)
            or not (0.0 <= float(self.guard_kan_min_pi) <= 1.0)
            or float(self.guard_kan_z_min) < 0.0
            or not (0.0 <= float(self.guard_blueprint_veto_pi) <= 1.0)
            or float(self.guard_blueprint_veto_z) < 0.0
            or float(self.di_guard_delta) < 0.0
            or float(self.di_guard_z_min) < 0.0
            or float(self.sparta_dq_min) < 0.0
            or float(self.sparta_dq_min_tactical) < 0.0
            or float(self.sparta_z_min) < 0.0
            or float(self.sparta_risky_di_dq_min) < 0.0
            or float(self.sparta_risky_di_z_min) < 0.0
        ):
            raise ValueError("Invalid guard_* threshold parameters")
        if self.guard_mode not in ("welch_z", "sparta_ev"):
            raise ValueError(f"Unsupported guard_mode={self.guard_mode!r}")
        if self.open_leaf_mode not in ("privq", "privq_boot", "vgrp_only", "vpub_actor"):
            raise ValueError(f"Unsupported open_leaf_mode={self.open_leaf_mode!r}")
        if self.rollout_style_mode not in ("root", "world"):
            raise ValueError(f"Unsupported rollout_style_mode={self.rollout_style_mode!r}")
        if int(self.k_prop) < 0 or float(self.infonce_temp) <= 0.0:
            raise ValueError("k_prop must be >= 0 and infonce_temp > 0.0")
        if not (0.0 <= float(self.infonce_min_ess_frac) < 1.0):
            raise ValueError(
                f"infonce_min_ess_frac must be in [0.0, 1.0), got {self.infonce_min_ess_frac}"
            )
        if int(self.opd_shard_size) < 1:
            raise ValueError("opd_shard_size must be >= 1")
        if int(self.dump_replays_games) < 0:
            raise ValueError("dump_replays_games must be >= 0 (0=disabled)")
        if int(self.cand_rec_loops) < 0 or int(self.s2_rollout_rec_loops) < 0:
            raise ValueError("cand_rec_loops and s2_rollout_rec_loops must be >= 0")
        if (not math.isfinite(float(self.loop_kl_exit_thr))) or float(self.loop_kl_exit_thr) < 0.0:
            raise ValueError("loop_kl_exit_thr must be finite and >= 0.0")


@dataclass
class SearchTelemetryAccumulator:
    """Running P1-25 telemetry accumulator for Design-C 2-stage TPU search."""

    decision_turns: int = 0
    hard_turns: int = 0
    tier1_resolved_turns: int = 0
    stage2_turns: int = 0
    live_wall_le3_turns: int = 0
    sashikomi_slots: int = 0
    searched_turns: int = 0
    search_overrides: int = 0
    riichi_invalid_worlds: int = 0
    total_worlds_sampled: int = 0
    agari_cert_applied: int = 0
    bayes_ess_ratio_sum: float = 0.0
    jensen_gap_sum: float = 0.0
    purif_gamma_sum: float = 0.0
    infonce_ess_frac_sum: float = 0.0
    infonce_roots: int = 0
    opd_roots_dumped: int = 0
    opd_shards_written: int = 0
    loop_kl_sum: float = 0.0
    loop_kl_count: int = 0
    loop_early_exit_turns: int = 0
    loop_kl_samples: list[np.ndarray] = field(default_factory=list)
    _loop_kl_sample_count: int = 0

    def record_stage0(self, *, lc_ge2_count: int, hard_count: int, cert_count: int = 0) -> None:
        self.decision_turns += int(lc_ge2_count)
        self.hard_turns += int(hard_count)
        self.agari_cert_applied += int(cert_count)

    def record_loop_kl(self, d_kl_vals: np.ndarray, *, early_exit_skipped: int = 0) -> None:
        arr = np.asarray(d_kl_vals, dtype=np.float32).reshape(-1)
        if arr.size > 0:
            finite = arr[np.isfinite(arr)]
            if finite.size > 0:
                self.loop_kl_sum += float(np.sum(finite, dtype=np.float64))
                self.loop_kl_count += int(finite.size)
                cap = 262144
                if self._loop_kl_sample_count < cap:
                    take = min(int(finite.size), cap - self._loop_kl_sample_count)
                    self.loop_kl_samples.append(
                        np.array(finite[:take], dtype=np.float32, copy=True)
                    )
                    self._loop_kl_sample_count += take
        self.loop_early_exit_turns += int(early_exit_skipped)

    def record_infonce(self, ess_frac_arr: np.ndarray) -> None:
        arr = np.asarray(ess_frac_arr, dtype=np.float64).reshape(-1)
        if arr.size > 0:
            self.infonce_ess_frac_sum += float(np.sum(arr))
            self.infonce_roots += int(arr.size)

    def record_search_batch(self, **counts: float) -> None:
        for attr, key in (
            ("searched_turns", "n_searched"),
            ("tier1_resolved_turns", "n_tier1_resolved"),
            ("stage2_turns", "n_stage2"),
            ("live_wall_le3_turns", "n_lw3"),
            ("sashikomi_slots", "n_sashikomi"),
            ("search_overrides", "n_overrides"),
            ("riichi_invalid_worlds", "n_riichi_invalid"),
            ("total_worlds_sampled", "n_worlds_total"),
            ("agari_cert_applied", "n_cert_applied"),
        ):
            setattr(self, attr, getattr(self, attr) + int(counts.get(key, 0)))
        self.bayes_ess_ratio_sum += float(counts["ess_ratio_sum"])
        self.jensen_gap_sum += float(counts["jensen_gap_sum"])
        self.purif_gamma_sum += float(counts["purif_gamma_sum"])

    def to_dict(self) -> dict[str, Any]:
        """Emit all mandatory P1-25 search telemetry fields for ClearML/JSON logging."""
        n_s, w_tot = float(self.searched_turns), float(self.total_worlds_sampled)
        d_t, h_t = float(self.decision_turns), float(self.hard_turns)
        n_ic = float(self.infonce_roots)
        if self.loop_kl_count > 0:
            loop_kl_mean = self.loop_kl_sum / float(self.loop_kl_count)
            if self.loop_kl_samples:
                loop_kl_p90 = float(np.percentile(np.concatenate(self.loop_kl_samples, axis=0), 90))
            else:
                loop_kl_p90 = 0.0
        else:
            loop_kl_mean = 0.0
            loop_kl_p90 = 0.0
        pre_exit_hard = self.hard_turns + self.loop_early_exit_turns
        loop_early_exit_rate = (
            float(self.loop_early_exit_turns) / float(pre_exit_hard) if pre_exit_hard > 0 else 0.0
        )
        return {
            "riichi_invalid_worlds": int(self.riichi_invalid_worlds),
            "riichi_invalid_world_rate": self.riichi_invalid_worlds / w_tot if w_tot > 0 else 0.0,
            "agari_cert_applied": int(self.agari_cert_applied),
            "bayes_ess_ratio": self.bayes_ess_ratio_sum / n_s if n_s > 0.0 else 1.0,
            "infonce_ess_frac": self.infonce_ess_frac_sum / n_ic if n_ic > 0.0 else 1.0,
            "jensen_gap": self.jensen_gap_sum / n_s if n_s > 0.0 else 0.0,
            "hard_turn_rate": h_t / d_t if d_t > 0 else 0.0,
            "tier1_resolve_rate": self.tier1_resolved_turns / h_t if h_t > 0 else 1.0,
            "search_calls": int(self.searched_turns),
            "search_overrides": int(self.search_overrides),
            "search_override_rate": self.search_overrides / n_s if n_s > 0.0 else 0.0,
            "search_purif_gamma": self.purif_gamma_sum / n_s if n_s > 0.0 else 1.0,
            "search_decision_turns": int(self.decision_turns),
            "search_hard_turns": int(self.hard_turns),
            "search_tier1_resolved_turns": int(self.tier1_resolved_turns),
            "search_stage2_turns": int(self.stage2_turns),
            "search_live_wall_le3_turns": int(self.live_wall_le3_turns),
            "search_sashikomi_slots": int(self.sashikomi_slots),
            "search_total_worlds_sampled": int(self.total_worlds_sampled),
            "opd_roots_dumped": int(self.opd_roots_dumped),
            "opd_shards_written": int(self.opd_shards_written),
            "loop_kl_mean": float(loop_kl_mean),
            "loop_kl_p90": float(loop_kl_p90),
            "loop_early_exit_rate": float(loop_early_exit_rate),
            "loop_early_exit_turns": int(self.loop_early_exit_turns),
        }


@runtime_checkable
class BeliefSearchPool(Protocol):
    """Host belief sampling & Stage-2 paired-CRN rollout pool contract."""

    def sample_worlds(
        self, game_indices: np.ndarray, k_worlds: int, **kwargs: Any
    ) -> dict[str, np.ndarray]: ...

    def rollout_shortlist(
        self,
        game_indices: np.ndarray,
        shortlist_mask: np.ndarray,
        k_worlds: int,
        rollout_depth: int,
        **kwargs: Any,
    ) -> dict[str, np.ndarray]: ...


class DesignCSearchCoordinator:
    """Mega-batched 2-stage TPU search coordinator wiring Stages 0, 1, and 2."""

    def __init__(
        self,
        cfg: SearchEvalConfig,
        *,
        actor_forward_fn: Callable[..., dict[str, Any]],
        eq_forward_fn: Callable[..., Any] | None = None,
        stage1_privq_fn: Callable[..., Any] | None = None,
        privq_params: Any = None,
        search_pool: BeliefSearchPool | None = None,
        vgrp_oracle: Any | None = None,
        sharding: Any = None,
        opd_shard_writer: OpdShardWriter | None = None,
    ) -> None:
        cfg.validate()
        if (
            cfg.search_mode != "0ply"
            and float(cfg.beta_mag) > 0.0
            and eq_forward_fn is None
            and not cfg.allow_self_eq
            and str(cfg.eq_ckpt or "").strip().lower() != "self"
        ):
            raise ValueError(
                "DesignCSearchCoordinator: beta_mag > 0 requires eq_forward_fn (--eq-ckpt); "
                "set --beta-mag 0.0 or --allow-self-eq to explicitly use cand_ckpt as self-anchor."
            )
        self.cfg = cfg
        self.actor_forward_fn = actor_forward_fn
        self.eq_forward_fn = eq_forward_fn
        self.stage1_privq_fn = stage1_privq_fn
        self.privq_params = privq_params
        self.search_pool = search_pool
        self.vgrp_oracle = vgrp_oracle
        self.sharding = sharding
        self.telemetry = SearchTelemetryAccumulator()
        self.opd_shard_writer: OpdShardWriter | None = (
            opd_shard_writer
            if opd_shard_writer is not None
            else (
                OpdShardWriter(
                    cfg.dump_opd_shards_out.strip(),
                    int(cfg.opd_shard_size),
                    wire_version=int(cfg.wire_version),
                )
                if str(cfg.dump_opd_shards_out or "").strip()
                else None
            )
        )
        self.record_debug_meta: bool = False
        self.last_batch_debug: dict[str, np.ndarray] | None = None
        self._last_sashikomi_count: int = 0
        self._last_sashikomi_slot: np.ndarray = np.zeros((0,), dtype=np.int32)
        self._s1_wave_seq: int = 0
        self._rb_dealin_seq: int = 0
        self._warned_rb_mfmc: bool = False
        self._warned_rb_unweighted: bool = False
        self._prefetch_pool: ThreadPoolExecutor | None = None

    def close(self) -> None:
        writer = getattr(self, "opd_shard_writer", None)
        if writer is not None:
            writer.flush()
            self.telemetry.opd_roots_dumped = writer.total_written
            self.telemetry.opd_shards_written = writer.shards_written
        pool = getattr(self, "_prefetch_pool", None)
        if pool is not None:
            self._prefetch_pool = None
            pool.shutdown(wait=True)
        sp_close = getattr(getattr(self, "search_pool", None), "close", None)
        if callable(sp_close):
            sp_close()

    def __del__(self) -> None:
        if not sys.is_finalizing():
            self.close()

    def pop_last_batch_debug(self) -> dict[str, np.ndarray] | None:
        meta = self.last_batch_debug
        self.last_batch_debug = None
        return meta

    def _build_shortlist_mask(
        self,
        lg_arr: np.ndarray,
        q0: np.ndarray,
        lcs: np.ndarray,
        cb: np.ndarray,
        *,
        desc_arr: np.ndarray | None = None,
        deal_in_prob: np.ndarray | None = None,
        ron_util_delta: np.ndarray | None = None,
        ron_util_delta_red5: np.ndarray | None = None,
        is_oorasu: np.ndarray | None = None,
        hero_rank: np.ndarray | None = None,
    ) -> np.ndarray:
        """Select top-`m` deduplicated Stage-2 shortlist (prior + Sashikomi + def anchor + top Q)."""
        g_sz, k_max = int(q0.shape[0]), int(q0.shape[1])
        mask = np.zeros((g_sz, k_max), dtype=np.bool_)
        self._last_sashikomi_count = 0
        self._last_sashikomi_slot = np.full((g_sz,), -1, dtype=np.int32)
        if g_sz == 0:
            return mask
        m, tau = int(self.cfg.shortlist_m), np.float32(self.cfg.tau)
        def_frac = float(self.cfg.opd_defensive_anchor_frac)

        lcs_i = np.asarray(lcs, dtype=np.int32)
        cb_b = np.asarray(cb, dtype=np.bool_)
        valid = np.arange(k_max, dtype=np.int32)[None, :] < lcs_i[:, None]
        has_non_cb = np.any(valid & (~cb_b), axis=-1, keepdims=True)
        ok = np.where(has_non_cb, valid & (~cb_b), valid)
        has_any = lcs_i > 0

        neg_inf = np.float32(-1.0e30)
        lg = np.where(ok, np.asarray(lg_arr, dtype=np.float32), neg_inf)
        # Pin prior_best strictly to true 0-ply argmax BEFORE twin mass merging.
        rows = np.arange(g_sz, dtype=np.int32)
        prior_best = np.argmax(lg, axis=-1).astype(np.int32)

        # Deduplicate same-tile (DISCARD, TSUMOGIRI) twins onto their higher-logit canonical slot,
        # preserving exact total tile mass via logaddexp(lg[keep], lg[drop]) before softmax.
        ok_dedup = ok.copy()
        lg_merged = lg
        kind: np.ndarray | None = None
        face: np.ndarray | None = None
        red: np.ndarray | None = None
        if desc_arr is not None:
            from hydra3_tpu.search_opd_tpu import DESC_COL_PRIMARY_RED

            kind = np.asarray(desc_arr[:, :, _DESC_COL_KIND], dtype=np.int32)
            face = np.asarray(desc_arr[:, :, _DESC_COL_PRIMARY_FACE], dtype=np.int32)
            red = np.asarray(desc_arr[:, :, DESC_COL_PRIMARY_RED], dtype=np.int32)
            opp_k = (
                (kind[:, :, None] == _KIND_DISCARD) & (kind[:, None, :] == _KIND_TSUMOGIRI)
            ) | ((kind[:, :, None] == _KIND_TSUMOGIRI) & (kind[:, None, :] == _KIND_DISCARD))
            same_t = (
                (face[:, :, None] >= 0)
                & (face[:, :, None] == face[:, None, :])
                & (red[:, :, None] == red[:, None, :])
            )
            twin_ij = ok[:, :, None] & ok[:, None, :] & opp_k & same_t
            idx_k = np.arange(k_max, dtype=np.int32)
            other_beats = (lg[:, None, :] > lg[:, :, None]) | (
                (lg[:, None, :] == lg[:, :, None]) & (idx_k[None, None, :] < idx_k[None, :, None])
            )
            is_dup = np.any(twin_ij & other_beats, axis=-1)
            ok_dedup = ok & (~is_dup)
            dup_match = twin_ij & ok_dedup[:, :, None] & is_dup[:, None, :]
            has_dup = np.any(dup_match, axis=-1)
            dup_idx = np.argmax(dup_match.astype(np.int32), axis=-1)
            dup_lg = np.take_along_axis(lg, dup_idx, axis=-1)
            safe_dup = np.where(has_dup, dup_lg, neg_inf)
            lg_merged = np.where(has_dup, np.logaddexp(lg, safe_dup), lg)

        lg_dedup = np.where(ok_dedup, lg_merged, neg_inf)
        mx_d = np.max(lg_dedup, axis=-1, keepdims=True)
        ex_d = np.where(
            ok_dedup, np.exp(np.maximum(lg_dedup - mx_d, np.float32(-80.0))), np.float32(0.0)
        )
        se_d = np.maximum(np.sum(ex_d, axis=-1, keepdims=True), np.float32(1.0e-30))
        pi_eff = np.where(ok_dedup, ex_d / se_d, np.float32(0.0))

        use_dynamic_m = bool(self.cfg.dynamic_shortlist_m) and (m >= 3)
        m_eff = min(m, 3) if use_dynamic_m else m
        cap = np.minimum(m_eff, np.sum(ok_dedup, axis=-1))
        log_pi = np.where(ok_dedup, np.log(np.maximum(pi_eff, np.float32(1.0e-30))), neg_inf)
        if bool(self.cfg.skip_stage1_privq):
            score = np.where(ok_dedup, log_pi, neg_inf)
        else:
            score = np.where(ok_dedup, np.asarray(q0, dtype=np.float32) + tau * log_pi, neg_inf)

        mask[rows[has_any], prior_best[has_any]] = True

        if use_dynamic_m:
            # S2 Dynamic Shortlist m in {2, 3}: always keep prior_best + #2 canonical candidate
            # whenever n_avail >= 2, then add a 3rd slot ONLY if (a) Sashikomi triggered,
            # (b) defensive anchor triggered, or (c) #3 canonical has pi_canon >= guard_min_pi.
            rem_after_pri = ok_dedup & (~mask)
            need_slot2 = has_any & (cap >= 2) & np.any(rem_after_pri, axis=-1)
            if bool(np.any(need_slot2)):
                s2_key = np.where(rem_after_pri, -score, np.float32(1.0e30))
                slot2_idx = np.argmin(s2_key, axis=-1).astype(np.int32)
                mask[rows[need_slot2], slot2_idx[need_slot2]] = True

            is_prior = np.arange(k_max, dtype=np.int32)[None, :] == prior_best[:, None]
            if (
                self.cfg.enable_sashikomi_shortlist
                and desc_arr is not None
                and kind is not None
                and face is not None
                and red is not None
                and ron_util_delta is not None
                and is_oorasu is not None
            ):
                not_4th = (
                    np.ones((g_sz,), dtype=np.bool_)
                    if hero_rank is None
                    else (np.asarray(hero_rank, dtype=np.int32) <= 3)
                )
                oo_b = np.asarray(is_oorasu, dtype=np.bool_) & not_4th & has_any & (cap >= 2)
                if bool(np.any(oo_b)):
                    rud_arr = np.asarray(ron_util_delta, dtype=np.float32)
                    rud_r5 = (
                        None
                        if ron_util_delta_red5 is None
                        else np.asarray(ron_util_delta_red5, dtype=np.float32)
                    )
                    is_disc_s = (
                        ((kind == _KIND_DISCARD) | (kind == _KIND_TSUMOGIRI))
                        & (face >= 0)
                        & (face < 34)
                    )
                    sash_cand = ok_dedup & (~is_prior) & is_disc_s & oo_b[:, None]
                    safe_f = np.where(is_disc_s, face, 0)
                    cand_rud = rud_arr[rows[:, None], safe_f]
                    if rud_r5 is not None:
                        for suit_i, f5 in enumerate((4, 13, 22)):
                            is_r5_slot = is_disc_s & (face == f5) & (red > 0)
                            cand_rud = np.where(
                                is_r5_slot, rud_r5[:, suit_i : suit_i + 1], cand_rud
                            )
                    rud_masked = np.where(sash_cand, cand_rud, neg_inf)
                    best_sash = np.argmax(rud_masked, axis=-1).astype(np.int32)
                    best_rud_val = rud_masked[rows, best_sash]
                    take_sash = oo_b & (best_rud_val > np.float32(0.015))
                    if bool(np.any(take_sash)):
                        add_sash = take_sash & (cap >= 3) & (~mask[rows, best_sash])
                        if bool(np.any(add_sash)):
                            mask[rows[add_sash], best_sash[add_sash]] = True
                        in_mask_sash = take_sash & mask[rows, best_sash]
                        self._last_sashikomi_count = int(np.sum(in_mask_sash))
                        self._last_sashikomi_slot = np.where(in_mask_sash, best_sash, -1).astype(
                            np.int32
                        )

            if (
                def_frac > 0.0
                and desc_arr is not None
                and kind is not None
                and face is not None
                and deal_in_prob is not None
            ):
                di_arr = np.asarray(deal_in_prob, dtype=np.float32)
                used_now = np.sum(mask, axis=-1)
                row_def_on = (
                    has_any & (cap > used_now) & (np.max(di_arr, axis=-1) > np.float32(0.02))
                )
                if bool(np.any(row_def_on)):
                    is_disc = (
                        ((kind == _KIND_DISCARD) | (kind == _KIND_TSUMOGIRI))
                        & (face >= 0)
                        & (face < 34)
                    )
                    def_cand = ok_dedup & (~is_prior) & is_disc & row_def_on[:, None]
                    has_def = np.any(def_cand, axis=-1)
                    if bool(np.any(has_def)):
                        safe_face = np.where(is_disc, face, 0)
                        cand_di = di_arr[rows[:, None], safe_face]
                        pos_inf = np.float32(1.0e30)
                        key_di = np.where(def_cand, cand_di, pos_inf)
                        key_ns = np.where(def_cand, -score, pos_inf)
                        ord1 = np.argsort(key_ns, axis=-1, kind="stable")
                        di_by_ord1 = np.take_along_axis(key_di, ord1, axis=-1)
                        ord2 = np.argsort(di_by_ord1, axis=-1, kind="stable")
                        best_def = np.take_along_axis(ord1, ord2, axis=-1)[:, 0].astype(np.int32)
                        add_def = has_def & (~mask[rows, best_def])
                        if bool(np.any(add_def)):
                            mask[rows[add_def], best_def[add_def]] = True

            used_now = np.sum(mask, axis=-1)
            need_slot3 = has_any & (cap > used_now)
            if bool(np.any(need_slot3)):
                pi_thr = np.float32(self.cfg.shortlist_slot3_min_pi)
                rem_cand3 = ok_dedup & (~mask) & (pi_eff >= pi_thr) & need_slot3[:, None]
                has_slot3 = np.any(rem_cand3, axis=-1)
                if bool(np.any(has_slot3)):
                    s3_key = np.where(rem_cand3, -score, np.float32(1.0e30))
                    slot3_idx = np.argmin(s3_key, axis=-1).astype(np.int32)
                    mask[rows[has_slot3], slot3_idx[has_slot3]] = True
            return mask

        # Fixed shortlist_m path (used when --no-dynamic-shortlist-m or shortlist_m <= 2).
        # Weapon 2: Oorasu Sashikomi shortlist slot (non-4th hero_rank <= 3 and ron_util_delta > 0.015).
        if (
            self.cfg.enable_sashikomi_shortlist
            and m >= 2
            and desc_arr is not None
            and kind is not None
            and face is not None
            and red is not None
            and ron_util_delta is not None
            and is_oorasu is not None
        ):
            not_4th = (
                np.ones((g_sz,), dtype=np.bool_)
                if hero_rank is None
                else (np.asarray(hero_rank, dtype=np.int32) <= 3)
            )
            oo_b = np.asarray(is_oorasu, dtype=np.bool_) & not_4th & has_any & (cap >= 2)
            if bool(np.any(oo_b)):
                rud_arr = np.asarray(ron_util_delta, dtype=np.float32)
                rud_r5 = (
                    None
                    if ron_util_delta_red5 is None
                    else np.asarray(ron_util_delta_red5, dtype=np.float32)
                )
                is_disc_s = (
                    ((kind == _KIND_DISCARD) | (kind == _KIND_TSUMOGIRI))
                    & (face >= 0)
                    & (face < 34)
                )
                sash_cand = ok_dedup & (~mask) & is_disc_s & oo_b[:, None]
                safe_f = np.where(is_disc_s, face, 0)
                cand_rud = rud_arr[rows[:, None], safe_f]
                if rud_r5 is not None:
                    for suit_i, f5 in enumerate((4, 13, 22)):
                        is_r5_slot = is_disc_s & (face == f5) & (red > 0)
                        cand_rud = np.where(is_r5_slot, rud_r5[:, suit_i : suit_i + 1], cand_rud)
                rud_masked = np.where(sash_cand, cand_rud, neg_inf)
                best_sash = np.argmax(rud_masked, axis=-1)
                best_rud_val = rud_masked[rows, best_sash]
                take_sash = oo_b & (best_rud_val > np.float32(0.015))
                if bool(np.any(take_sash)):
                    mask[rows[take_sash], best_sash[take_sash]] = True
                    self._last_sashikomi_count = int(np.sum(take_sash))
                    self._last_sashikomi_slot = np.where(take_sash, best_sash, -1).astype(np.int32)

        if (
            def_frac > 0.0
            and m >= 2
            and desc_arr is not None
            and kind is not None
            and face is not None
            and deal_in_prob is not None
        ):
            di_arr = np.asarray(deal_in_prob, dtype=np.float32)
            used_now = np.sum(mask, axis=-1)
            row_def_on = has_any & (cap > used_now) & (np.max(di_arr, axis=-1) > np.float32(0.02))
            if bool(np.any(row_def_on)):
                is_disc = (
                    ((kind == _KIND_DISCARD) | (kind == _KIND_TSUMOGIRI))
                    & (face >= 0)
                    & (face < 34)
                )
                def_cand = ok_dedup & (~mask) & is_disc & row_def_on[:, None]
                safe_face = np.where(is_disc, face, 0)
                cand_di = di_arr[rows[:, None], safe_face]
                pos_inf = np.float32(1.0e30)
                key_di = np.where(def_cand, cand_di, pos_inf)
                key_ns = np.where(def_cand, -score, pos_inf)
                ord1 = np.argsort(key_ns, axis=-1, kind="stable")
                di_by_ord1 = np.take_along_axis(key_di, ord1, axis=-1)
                ord2 = np.argsort(di_by_ord1, axis=-1, kind="stable")
                def_order = np.take_along_axis(ord1, ord2, axis=-1)
                def_slots_base = max(1, round(m * def_frac))
                def_slots = np.where(row_def_on, np.minimum(cap - used_now, def_slots_base), 0)
                n_take_def = np.minimum(def_slots, np.sum(def_cand, axis=-1))
                max_def = int(np.max(n_take_def))
                if max_def > 0:
                    top_def = def_order[:, :max_def]
                    take_m = np.arange(max_def, dtype=np.int32)[None, :] < n_take_def[:, None]
                    r_idx, c_idx = np.nonzero(take_m)
                    mask[r_idx, top_def[r_idx, c_idx]] = True

        rem_cand = ok_dedup & (~mask)
        rem_need = np.maximum(0, cap - np.sum(mask, axis=-1))
        max_rem = int(np.max(rem_need))
        if max_rem > 0:
            rem_key = np.where(rem_cand, -score, np.float32(1.0e30))
            rem_order = np.argsort(rem_key, axis=-1, kind="stable")[:, :max_rem]
            n_take_rem = np.minimum(rem_need, np.sum(rem_cand, axis=-1))
            take_r = np.arange(max_rem, dtype=np.int32)[None, :] < n_take_rem[:, None]
            r_idx, c_idx = np.nonzero(take_r)
            mask[r_idx, rem_order[r_idx, c_idx]] = True
        return mask

    def select_actions(
        self,
        tok_pub_128: np.ndarray,
        events_u32: np.ndarray,
        event_lens: np.ndarray,
        desc_bk: np.ndarray,
        legal_counts: np.ndarray,
        game_indices: np.ndarray | None = None,
        *,
        tok_ext_u16: np.ndarray | None = None,
        cand_feat_u16: np.ndarray | None = None,
    ) -> np.ndarray:
        """Select Hero action indices `[B]` int32 across Stage 0 -> Stage 1 -> Stage 2."""
        import jax
        import jax.numpy as jnp
        from hydra3_tpu.search_opd_tpu import (
            TOK_MATCH_COL_IS_HAITEI,
            TOK_MATCH_COL_LIVE_WALL_LT4,
            TOK_MATCH_ROW,
        )

        bsz = int(tok_pub_128.shape[0])
        g_idx = (
            np.arange(bsz, dtype=np.int32)
            if game_indices is None
            else np.asarray(game_indices, dtype=np.int32)
        )
        has_v73_in = (tok_ext_u16 is not None) and (cand_feat_u16 is not None)
        if int(self.cfg.wire_version) >= 7 and not has_v73_in:
            raise ValueError(
                f"DesignCSearchCoordinator.select_actions requires tok_ext_u16 and cand_feat_u16 "
                f"when wire_version={int(self.cfg.wire_version)} >= 7 "
                f"(got tok_ext_u16={'present' if tok_ext_u16 is not None else 'None'}, "
                f"cand_feat_u16={'present' if cand_feat_u16 is not None else 'None'})"
            )
        if has_v73_in:
            a_out = self.actor_forward_fn(
                tok_pub_128,
                events_u32,
                event_lens,
                desc_bk,
                legal_counts,
                tok_ext_u16,
                cand_feat_u16,
            )
        else:
            a_out = self.actor_forward_fn(
                tok_pub_128, events_u32, event_lens, desc_bk, legal_counts
            )
        enc_all = a_out.get("encoded")
        b2w_logits_all = a_out.get("b2_wait_logits")
        b1_all = a_out.get("b1_probs")
        b2w_probs_all = a_out.get("b2_wait_probs")
        b2d_all = a_out.get("b2_danger_logits")
        d_kl_all = a_out.get("d_kl_root")
        enc_on_dev = isinstance(enc_all, jax.Array)
        b2w_l_on_dev = enc_on_dev and isinstance(b2w_logits_all, jax.Array)

        # H3: Bundle Hero_0ply action_logits + all host-needed belief heads into 1 device_get.
        hero_fetch_keys: list[str] = []
        hero_fetch_vals: list[Any] = []
        for k_name, v_obj in (
            ("action_logits", a_out["action_logits"]),
            ("b1_probs", b1_all),
            ("b2_wait_logits", None if b2w_l_on_dev else b2w_logits_all),
            ("b2_wait_probs", b2w_probs_all),
            ("b2_danger_logits", b2d_all),
            ("d_kl_root", d_kl_all),
        ):
            if isinstance(v_obj, jax.Array):
                hero_fetch_keys.append(k_name)
                hero_fetch_vals.append(v_obj)
        fetched_host: dict[str, np.ndarray] = {}
        if hero_fetch_vals:
            got_host = jax.device_get(tuple(hero_fetch_vals))
            for k_name, arr_h in zip(hero_fetch_keys, got_host):
                fetched_host[k_name] = np.asarray(arr_h)

        def _host_opt(k_name: str, raw_v: Any) -> np.ndarray | None:
            if k_name in fetched_host:
                return fetched_host[k_name]
            return None if raw_v is None else np.asarray(raw_v)

        lg_np = np.asarray(
            fetched_host.get("action_logits", a_out["action_logits"]), dtype=np.float32
        )
        b1_np = _host_opt("b1_probs", b1_all)
        b2w_l_np = None if b2w_l_on_dev else _host_opt("b2_wait_logits", b2w_logits_all)
        b2w_p_np = _host_opt("b2_wait_probs", b2w_probs_all)
        b2d_np = _host_opt("b2_danger_logits", b2d_all)
        d_kl_root_np = _host_opt("d_kl_root", d_kl_all)

        lc_np = np.asarray(legal_counts, dtype=np.int32)
        desc_np = np.asarray(desc_bk, dtype=np.int8)

        eff_loop_kl_thr = 0.0 if bool(self.cfg.tactical_only) else float(self.cfg.loop_kl_exit_thr)
        hard_np, cb_np, ct_np, rii_np, oo_np, valid_np = _stage0_flags_and_hard_mask_np(
            lg_np,
            lc_np,
            desc_np,
            tok_pub_128,
            margin_thr=float(self.cfg.margin_thr),
            tactical_only=bool(self.cfg.tactical_only),
            tactical_contest_gate=bool(self.cfg.tactical_contest_gate),
            d_kl_root=d_kl_root_np,
            loop_kl_exit_thr=eff_loop_kl_thr,
        )
        if d_kl_root_np is not None:
            skipped_ee = 0
            if eff_loop_kl_thr > 0.0 and not bool(self.cfg.tactical_only):
                hard_no_ee, *_ = _stage0_flags_and_hard_mask_np(
                    lg_np,
                    lc_np,
                    desc_np,
                    tok_pub_128,
                    margin_thr=float(self.cfg.margin_thr),
                    tactical_only=False,
                    tactical_contest_gate=bool(self.cfg.tactical_contest_gate),
                )
                skipped_ee = int(np.sum(hard_no_ee & (~hard_np)))
            self.telemetry.record_loop_kl(d_kl_root_np[lc_np >= 2], early_exit_skipped=skipped_ee)
        opp_rii_np = _extract_opp_riichi_np(tok_pub_128)
        tok_arr_0 = np.asarray(tok_pub_128)
        lw_lt4_np = (lc_np >= 2) & (
            _tok_to_f32_np(tok_arr_0[:, TOK_MATCH_ROW, TOK_MATCH_COL_LIVE_WALL_LT4]) > 0.5
        )
        is_haitei_np = (lc_np >= 2) & (
            _tok_to_f32_np(tok_arr_0[:, TOK_MATCH_ROW, TOK_MATCH_COL_IS_HAITEI]) > 0.5
        )
        lw_est_np = np.rint(
            _tok_to_f32_np(tok_arr_0[:, TOK_MATCH_ROW, _TOK_MATCH_COL_LIVE_WALL]) * np.float32(70.0)
        ).astype(np.int32)
        is_lw0_np = is_haitei_np | (lw_lt4_np & (lw_est_np == 0))
        tact_high_np = (oo_np | opp_rii_np | rii_np | is_lw0_np).astype(np.bool_)
        lw_exact_max = int(self.cfg.lw_exact_max)
        if self.cfg.enable_live_wall_le3_solver and lw_exact_max >= 0:
            lw_exact_np = lw_lt4_np & (lw_est_np <= lw_exact_max)
            hard_np = hard_np | lw_exact_np
        else:
            lw_exact_np = np.zeros((bsz,), dtype=np.bool_)

        raw_prior = np.argmax(np.where(valid_np, lg_np, np.float32(-1.0e30)), axis=-1).astype(
            np.int32
        )
        safe_ok = np.where(
            np.any(valid_np & (~cb_np), axis=-1, keepdims=True), valid_np & (~cb_np), valid_np
        )
        safe_prior = np.argmax(np.where(safe_ok, lg_np, np.float32(-1.0e30)), axis=-1).astype(
            np.int32
        )
        has_ct = np.any(ct_np, axis=-1)
        ct_act = np.argmax(ct_np.astype(np.int32), axis=-1).astype(np.int32)
        chosen = np.where(has_ct, ct_act, safe_prior).astype(np.int32)

        if self.cfg.search_mode == "0ply":
            if not self.cfg.apply_cert_bottom_0ply:
                self.telemetry.record_stage0(
                    lc_ge2_count=int(np.sum(lc_np >= 2)), hard_count=0, cert_count=0
                )
                if self.record_debug_meta:
                    self.last_batch_debug = _empty_debug_meta(
                        bsz,
                        lg_np,
                        raw_prior,
                        raw_prior,
                        np.zeros((bsz,), dtype=np.bool_),
                        np.zeros((bsz,), dtype=np.bool_),
                    )
                return raw_prior
            cert_fired = (np.any(cb_np, axis=-1) | has_ct) & (chosen != raw_prior)
            self.telemetry.record_stage0(
                lc_ge2_count=int(np.sum(lc_np >= 2)),
                hard_count=0,
                cert_count=int(np.sum(cert_fired)),
            )
            if self.record_debug_meta:
                self.last_batch_debug = _empty_debug_meta(
                    bsz,
                    lg_np,
                    raw_prior,
                    chosen,
                    np.zeros((bsz,), dtype=np.bool_),
                    np.zeros((bsz,), dtype=np.bool_),
                )
            return chosen

        skip_s1 = bool(self.cfg.skip_stage1_privq) and (self.cfg.search_mode == "design_c_2stage")
        if ((not skip_s1) and self.stage1_privq_fn is None) or self.search_pool is None:
            raise RuntimeError(
                f"search_mode={self.cfg.search_mode!r} requires stage1_privq_fn and search_pool"
            )

        hard_ids = np.flatnonzero(hard_np)
        nonhard_cert = (~hard_np) & (np.any(cb_np, axis=-1) | has_ct) & (chosen != raw_prior)
        self.telemetry.record_stage0(
            lc_ge2_count=int(np.sum(lc_np >= 2)),
            hard_count=int(hard_ids.size),
            cert_count=int(np.sum(nonhard_cert)),
        )
        if hard_ids.size == 0:
            if self.record_debug_meta:
                self.last_batch_debug = _empty_debug_meta(
                    bsz,
                    lg_np,
                    raw_prior,
                    chosen,
                    hard_np,
                    np.zeros((bsz,), dtype=np.bool_),
                )
            return chosen

        stage2_used_np = np.zeros((bsz,), dtype=np.bool_) if self.record_debug_meta else None
        gather_enc_jit, gather_enc_b2w_jit, stage1_post_jit, stage2_post_jit = _get_search_jits()

        n_hard = int(hard_ids.size)
        k1_w = self.cfg.resolved_k1_worlds()
        k2_w = int(self.cfg.k_worlds)
        oracle_s1_k1 = bool(self.cfg.oracle_belief) and (not skip_s1)
        k1_s1 = 1 if oracle_s1_k1 else k1_w
        g_wave = (
            min(int(self.cfg.wave_size), 128)
            if oracle_s1_k1
            else max(1, int(self.cfg.wave_size) // k1_w)
        )
        sparta_ev_mode = self.cfg.guard_mode == "sparta_ev"
        sparta_kw: dict[str, Any] = {
            "sparta_ev_mode": sparta_ev_mode,
            "sparta_dq_min": float(self.cfg.sparta_dq_min),
            "sparta_dq_min_tactical": float(self.cfg.sparta_dq_min_tactical),
            "sparta_z_min": float(self.cfg.sparta_z_min),
            "sparta_risky_di_dq_min": float(self.cfg.sparta_risky_di_dq_min),
            "sparta_risky_di_z_min": float(self.cfg.sparta_risky_di_z_min),
        }
        use_rb_ply0 = bool(self.cfg.rao_blackwell_ply0_dealin) and (k1_w > k2_w)
        def_count = (
            0
            if self.cfg.oracle_belief
            else _resolve_defensive_count(k1_s1, float(self.cfg.opd_defensive_anchor_frac))
        )
        obscuro_k = int(self.cfg.obscuro_topk)
        obscuro_min_p = float(self.cfg.obscuro_min_prob)
        oo_tau = self.cfg.resolved_oorasu_tau()
        dedup_gate = self.cfg.resolved_dedup_margin_gate()
        b2_bias = float(self.cfg.resolved_b2_logit_bias())
        do_stage2_esc = (
            self.cfg.search_mode == "design_c_2stage" and int(self.cfg.rollout_depth) > 0
        )
        need_dealin = do_stage2_esc and (
            use_rb_ply0
            or float(self.cfg.opd_defensive_anchor_frac) > 0.0
            or self.cfg.enable_sashikomi_shortlist
            or (
                bool(self.cfg.enable_safety_guard)
                and (float(self.cfg.di_guard_z_min) > 0.0 or sparta_ev_mode)
            )
        )
        skip_s2_mask = (
            _compute_safe_early_s2_skip_mask_np(
                lg_np, lc_np, desc_np, tok_pub_128, valid_np, rii_np, oo_np, lw_est_np
            )
            if (do_stage2_esc and bool(self.cfg.skip_safe_early_s2) and (not skip_s1))
            else None
        )
        lw3_fn = (
            getattr(self.search_pool, "eval_live_wall_le3", None)
            if (self.cfg.enable_live_wall_le3_solver and lw_exact_max >= 0)
            else None
        )
        compute_dealin_fn = getattr(self.search_pool, "compute_dealin_batch", None)
        guard_kw: dict[str, float] = {
            "guard_z_min": float(self.cfg.guard_z_min),
            "guard_min_pi": float(self.cfg.guard_min_pi),
            "guard_kan_min_pi": float(self.cfg.guard_kan_min_pi),
            "guard_kan_z_min": float(self.cfg.guard_kan_z_min),
            "guard_blueprint_veto_pi": float(self.cfg.guard_blueprint_veto_pi),
            "guard_blueprint_veto_z": float(self.cfg.guard_blueprint_veto_z),
        }

        # Pass 1a: Run equilibrium magnet ONCE across ALL hard_ids (skipped when beta_mag == 0.0),
        # overlapping chunk i+1 H2D + enqueue behind chunk i TPU execution when n_hard > max_eq_b.
        eq_lg_hard_np: np.ndarray | None = None
        if float(self.cfg.beta_mag) > 0.0 and self.eq_forward_fn is not None:
            eq_lg_hard_np = np.zeros((n_hard, 32), dtype=np.float32)
            max_eq_b = _EQ_BUCKETS[-1]
            eq_inflight: tuple[int, int, Any] | None = None
            for off in range(0, n_hard, max_eq_b):
                c_ids = hard_ids[off : off + max_eq_b]
                c_sz = int(c_ids.size)
                b_eq = _pick_s2_bucket(c_sz, _EQ_BUCKETS)
                eq_raw_in: tuple[np.ndarray, ...] = (
                    _pad_to_gwave(np.ascontiguousarray(tok_pub_128[c_ids]), b_eq),
                    _pad_to_gwave(np.ascontiguousarray(events_u32[c_ids], dtype=np.uint32), b_eq),
                    _pad_to_gwave(np.ascontiguousarray(event_lens[c_ids], dtype=np.int32), b_eq),
                    _pad_to_gwave(np.ascontiguousarray(desc_np[c_ids], dtype=np.int8), b_eq),
                    _pad_to_gwave(np.ascontiguousarray(lc_np[c_ids], dtype=np.int32), b_eq),
                )
                if has_v73_in:
                    assert tok_ext_u16 is not None and cand_feat_u16 is not None
                    eq_raw_in = eq_raw_in + (
                        _pad_to_gwave(np.ascontiguousarray(tok_ext_u16[c_ids]), b_eq),
                        _pad_to_gwave(np.ascontiguousarray(cand_feat_u16[c_ids]), b_eq),
                    )
                eq_dev_in = _device_put_tuple(eq_raw_in, self.sharding)
                eq_raw = self.eq_forward_fn(*eq_dev_in)
                eq_val = eq_raw["action_logits"] if isinstance(eq_raw, dict) else eq_raw
                if isinstance(eq_val, jax.Array):
                    _prefetch_d2h(eq_val)
                if eq_inflight is not None:
                    p_off, p_sz, p_val = eq_inflight
                    eq_h = np.asarray(
                        jax.device_get(p_val) if isinstance(p_val, jax.Array) else p_val,
                        dtype=np.float32,
                    )
                    eq_lg_hard_np[p_off : p_off + p_sz] = eq_h[:p_sz]
                eq_inflight = (off, c_sz, eq_val)
            if eq_inflight is not None:
                p_off, p_sz, p_val = eq_inflight
                eq_h = np.asarray(
                    jax.device_get(p_val) if isinstance(p_val, jax.Array) else p_val,
                    dtype=np.float32,
                )
                eq_lg_hard_np[p_off : p_off + p_sz] = eq_h[:p_sz]
        elif float(self.cfg.beta_mag) > 0.0 and (
            self.cfg.allow_self_eq or str(self.cfg.eq_ckpt or "").strip().lower() == "self"
        ):
            eq_lg_hard_np = np.ascontiguousarray(lg_np[hard_ids], dtype=np.float32)

        # Pass 1b: Stage-1 across ALL hard_ids in g_wave chunks (compute_dealin=False skips 95%+
        # of DealIn/V_GRP CPU work!), with async CPU||TPU prefetch of wave i+1 while TPU runs i.
        best_hard = np.array(chosen[hard_ids], dtype=np.int32, copy=True)
        ov_hard = np.zeros((n_hard,), dtype=np.bool_)
        jen_hard = np.zeros((n_hard,), dtype=np.float32)
        pur_hard = np.zeros((n_hard,), dtype=np.float32)
        ess_hard = np.zeros((n_hard,), dtype=np.float32)
        q_bar_0_hard = np.zeros((n_hard, 32), dtype=np.float32)
        cert_cand_hard = (np.any(cb_np[hard_ids], axis=-1) | has_ct[hard_ids]).copy()
        riichi_inv_tot = 0

        z_hard = np.zeros((n_hard,), dtype=np.float32) if self.record_debug_meta else None
        q_s2_hard = np.zeros((n_hard, 32), dtype=np.float32) if self.record_debug_meta else None
        lat_frac_hard = np.zeros((n_hard,), dtype=np.float32) if self.record_debug_meta else None
        di_bk_hard = np.zeros((n_hard, 32), dtype=np.float32) if self.record_debug_meta else None
        is_lw_hard = np.zeros((n_hard,), dtype=np.bool_) if self.record_debug_meta else None
        sash_slot_hard = np.full((n_hard,), -1, dtype=np.int32) if self.record_debug_meta else None

        lw_h_list: list[int] = []
        esc_h_list: list[int] = []
        p2_records: dict[int, tuple[np.ndarray, np.ndarray, float, float, float]] = {}
        fallback_di: dict[int, tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]] = {}

        # Bypass Stage-1 PrivQ on lw == 0 analytical roots (and all roots under --skip-stage1-privq).
        lw0_bypass_np = (
            lw_exact_np & (lw_est_np == 0)
            if (lw3_fn is not None and lw_exact_max >= 0 and self.cfg.enable_live_wall_le3_solver)
            else np.zeros((bsz,), dtype=np.bool_)
        )
        if skip_s1:
            s1_h_ids = np.zeros((0,), dtype=np.int32)
            lw0_h_ids = np.zeros((0,), dtype=np.int32)
        else:
            s1_h_ids = np.flatnonzero(~lw0_bypass_np[hard_ids]).astype(np.int32)
            lw0_h_ids = np.flatnonzero(lw0_bypass_np[hard_ids]).astype(np.int32)
        n_s1 = int(s1_h_ids.size)
        n_lw0 = int(lw0_h_ids.size)
        n_skip_s1_worlds = 0

        starts = list(range(0, n_s1, g_wave))
        n_waves = len(starts)
        use_s1_tail32 = (g_wave > 32) and ((32 * k1_s1) % 128 == 0)
        use_s1_tail16 = (g_wave > 16) and (g_wave <= 32) and ((16 * k1_s1) % 128 == 0)
        can_async_prefetch = (
            (n_waves > 1)
            and (not enc_on_dev)
            and (getattr(self.search_pool, "bnet_sample_fn", None) is None)
            and (getattr(self.search_pool, "infonce_score_fn", None) is None)
        )
        need_p2_state = do_stage2_esc or (lw3_fn is not None)
        search_pool = self.search_pool
        assert search_pool is not None

        has_bnet_sp_all = getattr(search_pool, "bnet_sample_fn", None) is not None
        has_infonce_sp_all = getattr(search_pool, "infonce_score_fn", None) is not None
        use_unique_pps_sp = bool(
            getattr(search_pool, "infonce_unique_pps", self.cfg.infonce_unique_pps)
        )
        if skip_s1:
            # PathB-P0-2: Completely bypass Stage-1 PrivQ and tier1_resolved filtering.
            # Sample Stage-2 worlds directly with encode_priv_extra=False and escalate all hard turns.
            k_sample_skip = k1_w if use_rb_ply0 else k2_w
            def_count_skip = (
                0
                if self.cfg.oracle_belief
                else _resolve_defensive_count(
                    k_sample_skip, float(self.cfg.opd_defensive_anchor_frac)
                )
            )
            has_bnet_sp = has_bnet_sp_all
            has_infonce_sp = has_infonce_sp_all
            chunk_sz_skip = (
                g_wave
                if has_bnet_sp
                else (_INFONCE_G_BUCKETS[-1] if has_infonce_sp else max(1, n_hard))
            )
            for s_off in range(0, n_hard, chunk_sz_skip):
                h_sub = np.arange(s_off, min(n_hard, s_off + chunk_sz_skip), dtype=np.int32)
                g_sub = hard_ids[h_sub]
                nr_sub = int(g_sub.size)
                if has_bnet_sp and nr_sub < g_wave:
                    w_ids_sub = np.concatenate(
                        [g_sub, np.repeat(g_sub[-1:], g_wave - nr_sub)]
                    ).astype(np.int32)
                elif has_infonce_sp and (not has_bnet_sp):
                    b_ic = _pick_infonce_g_bucket(nr_sub)
                    w_ids_sub = (
                        np.concatenate([g_sub, np.repeat(g_sub[-1:], b_ic - nr_sub)]).astype(
                            np.int32
                        )
                        if nr_sub < b_ic
                        else g_sub.astype(np.int32)
                    )
                else:
                    w_ids_sub = g_sub.astype(np.int32)
                self._s1_wave_seq += 1
                sk_seed = (int(self.cfg.seed) ^ (self._s1_wave_seq * 0x9E3779B97F4A7C15)) & (
                    (1 << 64) - 1
                )
                if enc_on_dev:
                    assert enc_all is not None
                    dev_sh = self.sharding if self.sharding is not None else enc_all.sharding
                    (w_ids_d,) = _device_put_tuple((w_ids_sub,), dev_sh)
                    if b2w_l_on_dev:
                        enc_sub, b2w_l_sub = gather_enc_b2w_jit(enc_all, b2w_logits_all, w_ids_d)
                    else:
                        enc_sub = gather_enc_jit(enc_all, w_ids_d)
                        b2w_l_sub = (
                            None if b2w_l_np is None else np.ascontiguousarray(b2w_l_np[w_ids_sub])
                        )
                else:
                    enc_sub = (
                        None
                        if enc_all is None
                        else np.ascontiguousarray(np.asarray(enc_all)[w_ids_sub])
                    )
                    b2w_l_sub = (
                        None if b2w_l_np is None else np.ascontiguousarray(b2w_l_np[w_ids_sub])
                    )
                ws_sk = search_pool.sample_worlds(
                    np.ascontiguousarray(g_idx[w_ids_sub], dtype=np.int32),
                    k_sample_skip,
                    n_real=nr_sub,
                    k2_worlds=k2_w,
                    defensive_count=def_count_skip,
                    compute_dealin=False,
                    compute_ron_util=False,
                    encode_priv_extra=False,
                    b2_logit_bias=b2_bias,
                    oracle_belief=bool(self.cfg.oracle_belief),
                    store_all_worlds=use_rb_ply0,
                    seed=sk_seed,
                    tok_pub_128=np.ascontiguousarray(tok_pub_128[w_ids_sub]),
                    encoded=enc_sub,
                    b1_probs=None if b1_np is None else np.ascontiguousarray(b1_np[w_ids_sub]),
                    b2_wait_logits=b2w_l_sub,
                    b2_wait_probs=(
                        None if b2w_p_np is None else np.ascontiguousarray(b2w_p_np[w_ids_sub])
                    ),
                    b2_danger_logits=(
                        None if b2d_np is None else np.ascontiguousarray(b2d_np[w_ids_sub])
                    ),
                )
                use_ht_sk = use_unique_pps_sp and ("infonce_ess_frac" in ws_sk)
                if "infonce_ess_frac" in ws_sk:
                    self.telemetry.record_infonce(np.asarray(ws_sk["infonce_ess_frac"])[:nr_sub])
                wv_sk_all = (np.asarray(ws_sk["world_valid"])[:nr_sub] > 0).astype(np.uint8)
                riichi_inv_tot += int(np.sum(wv_sk_all <= 0))
                n_skip_s1_worlds += nr_sub * int(wv_sk_all.shape[1])
                wv_sk_k2 = wv_sk_all[:, :k2_w]
                ll_sk_k2 = np.ascontiguousarray(
                    ws_sk["log_lik_delta"][:nr_sub, :k2_w], dtype=np.float32
                )
                wn_sk, ess_sk, vf_sk = _compute_ess_bayes_weights_np(
                    ll_sk_k2,
                    wv_sk_k2,
                    float(self.cfg.target_ess_ratio),
                    bypass_ess_temper=use_ht_sk,
                )
                ess_hard[h_sub] = ess_sk
                di_raw_sk = ws_sk.get("deal_in_prob") if compute_dealin_fn is None else None
                rud_raw_sk = ws_sk.get("ron_util_delta") if compute_dealin_fn is None else None
                rud5_raw_sk = (
                    ws_sk.get("ron_util_delta_red5") if compute_dealin_fn is None else None
                )
                for loc_i in range(nr_sub):
                    h_i = int(h_sub[loc_i])
                    g_i = int(g_sub[loc_i])
                    tau_i = float(oo_tau) if bool(oo_np[g_i]) else float(self.cfg.tau)
                    p2_records[h_i] = (
                        np.zeros((k2_w, 32), dtype=np.float32),
                        wn_sk[loc_i].copy(),
                        float(ess_sk[loc_i]),
                        float(vf_sk[loc_i]),
                        tau_i,
                    )
                    if di_raw_sk is not None or rud_raw_sk is not None or rud5_raw_sk is not None:
                        fallback_di[h_i] = (
                            None if di_raw_sk is None else np.asarray(di_raw_sk)[loc_i].copy(),
                            None if rud_raw_sk is None else np.asarray(rud_raw_sk)[loc_i].copy(),
                            None if rud5_raw_sk is None else np.asarray(rud5_raw_sk)[loc_i].copy(),
                        )
                    if lw3_fn is not None and bool(lw_exact_np[g_i]):
                        lw_h_list.append(h_i)
                    elif do_stage2_esc:
                        esc_h_list.append(h_i)

        def _prep_cpu_wave(
            start_i: int,
        ) -> tuple[
            np.ndarray,
            np.ndarray,
            int,
            int,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            Any,
            np.ndarray | None,
            Any,
            np.ndarray | None,
            np.ndarray | None,
            int,
        ]:
            h_chunk_i = s1_h_ids[start_i : start_i + g_wave]
            chunk_i = hard_ids[h_chunk_i]
            n_real_i = int(chunk_i.size)
            # H3 + PathB-P2-4: G=16 (1024-row at K=64) or G=32 tail bucket halves Stage-1 padding.
            if use_s1_tail16 and n_real_i <= 16:
                g_cur_i = 16
            elif use_s1_tail32 and n_real_i <= 32:
                g_cur_i = 32
            else:
                g_cur_i = g_wave
            w_ids_i = (
                np.concatenate([chunk_i, np.repeat(chunk_i[-1:], g_cur_i - n_real_i)])
                if n_real_i < g_cur_i
                else chunk_i
            ).astype(np.int32)
            self._s1_wave_seq += 1
            wave_seed_i = (int(self.cfg.seed) ^ (self._s1_wave_seq * 0x9E3779B97F4A7C15)) & (
                (1 << 64) - 1
            )
            g_idx_w = np.ascontiguousarray(g_idx[w_ids_i], dtype=np.int32)
            tok_w = np.ascontiguousarray(tok_pub_128[w_ids_i])
            b1_w = None if b1_np is None else np.ascontiguousarray(b1_np[w_ids_i])
            b2w_p_w = None if b2w_p_np is None else np.ascontiguousarray(b2w_p_np[w_ids_i])
            b2d_w = None if b2d_np is None else np.ascontiguousarray(b2d_np[w_ids_i])
            if enc_on_dev:
                assert enc_all is not None
                dev_sh = self.sharding if self.sharding is not None else enc_all.sharding
                if (
                    has_infonce_sp_all
                    and (not has_bnet_sp_all)
                    and (not b2w_l_on_dev)
                    and n_real_i <= _INFONCE_G_BUCKETS[-1]
                ):
                    b_ic_i = _pick_infonce_g_bucket(n_real_i)
                    w_ids_enc_i = (
                        np.concatenate(
                            [chunk_i, np.repeat(chunk_i[-1:], b_ic_i - n_real_i)]
                        ).astype(np.int32)
                        if n_real_i < b_ic_i
                        else chunk_i.astype(np.int32)
                    )
                else:
                    w_ids_enc_i = w_ids_i
                (w_ids_d,) = _device_put_tuple((w_ids_enc_i,), dev_sh)
                if b2w_l_on_dev:
                    enc_w, b2w_l_w = gather_enc_b2w_jit(enc_all, b2w_logits_all, w_ids_d)
                else:
                    enc_w = gather_enc_jit(enc_all, w_ids_d)
                    b2w_l_w = None if b2w_l_np is None else np.ascontiguousarray(b2w_l_np[w_ids_i])
            else:
                enc_w = (
                    None if enc_all is None else np.ascontiguousarray(np.asarray(enc_all)[w_ids_i])
                )
                b2w_l_w = None if b2w_l_np is None else np.ascontiguousarray(b2w_l_np[w_ids_i])
            return (
                h_chunk_i,
                chunk_i,
                n_real_i,
                g_cur_i,
                w_ids_i,
                g_idx_w,
                tok_w,
                enc_w,
                b1_w,
                b2w_l_w,
                b2w_p_w,
                b2d_w,
                wave_seed_i,
            )

        def _run_sample_worlds(
            g_idx_w: np.ndarray,
            n_real_i: int,
            tok_w: np.ndarray,
            enc_w: Any,
            b1_w: np.ndarray | None,
            b2w_l_w: Any,
            b2w_p_w: np.ndarray | None,
            b2d_w: np.ndarray | None,
            wave_seed_i: int,
        ) -> dict[str, np.ndarray]:
            return search_pool.sample_worlds(
                g_idx_w,
                k1_s1,
                n_real=n_real_i,
                k2_worlds=k2_w,
                defensive_count=def_count,
                compute_dealin=False,
                compute_ron_util=False,
                b2_logit_bias=b2_bias,
                oracle_belief=bool(self.cfg.oracle_belief),
                store_all_worlds=use_rb_ply0,
                seed=wave_seed_i,
                tok_pub_128=tok_w,
                encoded=enc_w,
                b1_probs=b1_w,
                b2_wait_logits=b2w_l_w,
                b2_wait_probs=b2w_p_w,
                b2_danger_logits=b2d_w,
            )

        def _enqueue_s1_wave(
            cur_prep_i: tuple[
                np.ndarray,
                np.ndarray,
                int,
                int,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                Any,
                np.ndarray | None,
                Any,
                np.ndarray | None,
                np.ndarray | None,
                int,
            ],
            ws_i: dict[str, np.ndarray],
        ) -> tuple[np.ndarray, np.ndarray, int, dict[str, np.ndarray], Any]:
            nonlocal riichi_inv_tot
            h_chunk, chunk, n_real, g_cur, w_ids, tok_w_h = (
                cur_prep_i[0],
                cur_prep_i[1],
                cur_prep_i[2],
                cur_prep_i[3],
                cur_prep_i[4],
                cur_prep_i[6],
            )
            if "infonce_ess_frac" in ws_i:
                self.telemetry.record_infonce(np.asarray(ws_i["infonce_ess_frac"])[:n_real])
            w_val_full = (np.asarray(ws_i["world_valid"]) > 0).astype(np.uint8)
            riichi_inv_tot += int(np.sum(w_val_full[:n_real] <= 0))
            ll_full = np.ascontiguousarray(ws_i["log_lik_delta"], dtype=np.float32)

            ev_w_h = np.ascontiguousarray(events_u32[w_ids], dtype=np.uint32)
            el_w_h = np.ascontiguousarray(event_lens[w_ids], dtype=np.int32)
            desc_w_h = np.ascontiguousarray(desc_np[w_ids], dtype=np.int8)
            lc_w_h = np.ascontiguousarray(lc_np[w_ids], dtype=np.int32)
            eq_w_h = None if eq_lg_hard_np is None else _pad_to_gwave(eq_lg_hard_np[h_chunk], g_cur)

            s1_put_raw: tuple[Any, ...] = (
                tok_w_h,
                ev_w_h,
                el_w_h,
                desc_w_h,
                lc_w_h,
                np.ascontiguousarray(ws_i["priv_extra"]),
                ll_full,
                w_val_full,
                np.ascontiguousarray(lg_np[w_ids], dtype=np.float32),
                eq_w_h,
                np.ascontiguousarray(cb_np[w_ids], dtype=np.bool_),
                np.ascontiguousarray(ct_np[w_ids], dtype=np.bool_),
                np.ascontiguousarray(rii_np[w_ids], dtype=np.bool_),
                np.ascontiguousarray(oo_np[w_ids], dtype=np.bool_),
                np.ascontiguousarray(tact_high_np[w_ids], dtype=np.bool_),
            )
            if has_v73_in:
                assert tok_ext_u16 is not None and cand_feat_u16 is not None
                s1_put_raw = s1_put_raw + (
                    np.ascontiguousarray(tok_ext_u16[w_ids]),
                    np.ascontiguousarray(cand_feat_u16[w_ids]),
                )
            s1_put_dev = _device_put_tuple(s1_put_raw, self.sharding)
            (
                tok_w_d,
                ev_w_d,
                el_w_d,
                desc_w_d,
                lc_w_d,
                priv_w_d,
                ll_w_d,
                wv_w_d,
                lg_w_d,
                eq_lg_w_d,
                cb_w_d,
                ct_w_d,
                rii_w_d,
                oo_w_d,
                tact_w_d,
            ) = s1_put_dev[:15]

            assert self.stage1_privq_fn is not None
            if has_v73_in:
                q_priv_w = self.stage1_privq_fn(
                    self.privq_params,
                    tok_w_d,
                    ev_w_d,
                    el_w_d,
                    desc_w_d,
                    lc_w_d,
                    priv_w_d,
                    s1_put_dev[15],
                    s1_put_dev[16],
                )
            else:
                q_priv_w = self.stage1_privq_fn(
                    self.privq_params,
                    tok_w_d,
                    ev_w_d,
                    el_w_d,
                    desc_w_d,
                    lc_w_d,
                    priv_w_d,
                )
            # PathB-P2-2: Oracle belief runs Stage-1 PrivQ at K=1 (64x faster), then tiles K=1->2
            # on device so stage1_post_jit sees n_ess=2>1 with identical var=0, se=sigma_epi.
            if oracle_s1_k1 and int(q_priv_w.shape[1]) == 1:
                q_priv_post = jnp.repeat(q_priv_w, 2, axis=1)
                ll_post = jnp.repeat(ll_w_d, 2, axis=1)
                wv_post = jnp.repeat(wv_w_d, 2, axis=1)
            else:
                q_priv_post, ll_post, wv_post = q_priv_w, ll_w_d, wv_w_d
            use_ht_s1 = use_unique_pps_sp and ("infonce_ess_frac" in ws_i)
            host_s1_dev, dev_s1_state = stage1_post_jit(
                q_priv_post,
                ll_post,
                wv_post,
                lg_w_d,
                eq_lg_w_d,
                lc_w_d,
                desc_w_d,
                cb_w_d,
                ct_w_d,
                rii_w_d,
                oo_w_d,
                tact_w_d,
                target_ess_ratio=float(self.cfg.target_ess_ratio),
                bypass_ess_temper=use_ht_s1,
                tau=float(self.cfg.tau),
                oorasu_tau=oo_tau,
                margin_delta=float(self.cfg.margin_delta),
                dedup_margin_gate=dedup_gate,
                s1_disagree_z_min=float(self.cfg.s1_disagree_z_min),
                beta_mag=float(self.cfg.beta_mag),
                c_q=float(self.cfg.c_q),
                sigma_epi=float(self.cfg.sigma_epi_s1),
                welch_z0=float(self.cfg.welch_z0),
                do_stage2_esc=do_stage2_esc,
                obscuro_k=obscuro_k,
                obscuro_min_p=obscuro_min_p,
                allow_self_eq=bool(self.cfg.allow_self_eq),
                enable_safety_guard=bool(self.cfg.enable_safety_guard),
                use_split_half_guard=bool(self.cfg.use_split_half_guard),
                **sparta_kw,
                **guard_kw,
            )
            w_norm_w, _ess_w_d, vfrac_w_d, tau_w_d = dev_s1_state
            # H3: Single bundled D2H fetch per wave (eliminates 2nd serial device_get!).
            fetch_bundle = (
                (host_s1_dev, q_priv_w, w_norm_w, vfrac_w_d, tau_w_d)
                if need_p2_state
                else (host_s1_dev,)
            )
            for item in host_s1_dev:
                _prefetch_d2h(item)
            if need_p2_state:
                for item in (q_priv_w, w_norm_w, vfrac_w_d, tau_w_d):
                    _prefetch_d2h(item)
            return h_chunk, chunk, n_real, ws_i, fetch_bundle

        def _drain_s1_wave(
            inflight_i: tuple[np.ndarray, np.ndarray, int, dict[str, np.ndarray], Any],
        ) -> None:
            h_chunk, chunk, n_real, ws_i, fetch_bundle = inflight_i
            got_bundle = jax.device_get(fetch_bundle)
            best_h, ov_h, esc_h, jen_h, pur_h, ess_h, q_bar_0_h, z_s1_h = got_bundle[0]

            if self.cfg.allow_stage1_override:
                best_c = np.array(best_h[:n_real], dtype=np.int32, copy=True)
                best_hard[h_chunk] = best_c
                if obscuro_k > 0:
                    ov_hard[h_chunk] = (lc_np[chunk] >= 2) & (best_c != safe_prior[chunk])
                else:
                    ov_hard[h_chunk] = np.asarray(ov_h[:n_real], dtype=np.bool_)
            jen_hard[h_chunk] = np.asarray(jen_h[:n_real], dtype=np.float32)
            pur_hard[h_chunk] = np.asarray(pur_h[:n_real], dtype=np.float32)
            ess_c = np.asarray(ess_h[:n_real], dtype=np.float32)
            ess_hard[h_chunk] = ess_c
            q_bar_0_hard[h_chunk] = np.asarray(q_bar_0_h[:n_real], dtype=np.float32)
            if z_hard is not None:
                z_hard[h_chunk] = np.asarray(z_s1_h[:n_real], dtype=np.float32)

            is_lw_c = (
                lw_exact_np[chunk] if lw3_fn is not None else np.zeros((n_real,), dtype=np.bool_)
            )
            is_esc_c = (
                np.asarray(esc_h[:n_real], dtype=np.bool_)
                if do_stage2_esc
                else np.zeros((n_real,), dtype=np.bool_)
            )
            if skip_s2_mask is not None:
                is_esc_c = is_esc_c & (~skip_s2_mask[chunk])
            p2_loc = np.flatnonzero(is_lw_c | is_esc_c)
            if p2_loc.size > 0:
                q_priv_np = np.asarray(got_bundle[1], dtype=np.float32)
                w_norm_np = np.asarray(got_bundle[2], dtype=np.float32)
                vfrac_np = np.asarray(got_bundle[3], dtype=np.float32)
                tau_np = np.asarray(got_bundle[4], dtype=np.float32)
                di_raw = ws_i.get("deal_in_prob") if compute_dealin_fn is None else None
                rud_raw = ws_i.get("ron_util_delta") if compute_dealin_fn is None else None
                rud5_raw = ws_i.get("ron_util_delta_red5") if compute_dealin_fn is None else None
                for loc_i in p2_loc.tolist():
                    h_i = int(h_chunk[loc_i])
                    if oracle_s1_k1 and int(q_priv_np.shape[1]) == 1:
                        q_rec = np.broadcast_to(q_priv_np[loc_i, :1, :], (k2_w, 32)).copy()
                        vf_i = float(vfrac_np[loc_i])
                        wn_rec = (
                            np.full((k2_w,), 1.0 / float(k2_w), dtype=np.float32)
                            if vf_i > 0.0
                            else np.zeros((k2_w,), dtype=np.float32)
                        )
                    else:
                        q_rec = q_priv_np[loc_i].copy()
                        wn_rec = w_norm_np[loc_i].copy()
                    p2_records[h_i] = (
                        q_rec,
                        wn_rec,
                        float(ess_c[loc_i]),
                        float(vfrac_np[loc_i]),
                        float(tau_np[loc_i]),
                    )
                    if di_raw is not None or rud_raw is not None or rud5_raw is not None:
                        fallback_di[h_i] = (
                            None if di_raw is None else np.asarray(di_raw)[loc_i].copy(),
                            None if rud_raw is None else np.asarray(rud_raw)[loc_i].copy(),
                            None if rud5_raw is None else np.asarray(rud5_raw)[loc_i].copy(),
                        )
                    if bool(is_lw_c[loc_i]):
                        lw_h_list.append(h_i)
                    if bool(is_esc_c[loc_i]):
                        esc_h_list.append(h_i)

        pending_fut: Future[dict[str, np.ndarray]] | None = None
        next_prep: (
            tuple[
                np.ndarray,
                np.ndarray,
                int,
                int,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                Any,
                np.ndarray | None,
                Any,
                np.ndarray | None,
                np.ndarray | None,
                int,
            ]
            | None
        ) = None
        inflight_prev: tuple[np.ndarray, np.ndarray, int, dict[str, np.ndarray], Any] | None = None
        try:
            # H3: Inter-wave Stage-1 pipeline — enqueue wave i+1 BEFORE calling device_get(wave i).
            for w_i, start in enumerate(starts):
                if can_async_prefetch:
                    if w_i == 0:
                        cur_prep = _prep_cpu_wave(start)
                        ws = _run_sample_worlds(
                            cur_prep[5],
                            cur_prep[2],
                            cur_prep[6],
                            cur_prep[7],
                            cur_prep[8],
                            cur_prep[9],
                            cur_prep[10],
                            cur_prep[11],
                            cur_prep[12],
                        )
                    else:
                        assert pending_fut is not None and next_prep is not None
                        cur_prep = next_prep
                        ws = pending_fut.result()
                        pending_fut = None
                        next_prep = None
                    if w_i + 1 < n_waves:
                        next_prep = _prep_cpu_wave(starts[w_i + 1])
                        if self._prefetch_pool is None:
                            self._prefetch_pool = ThreadPoolExecutor(
                                max_workers=1, thread_name_prefix="s1-prefetch"
                            )
                        pending_fut = self._prefetch_pool.submit(
                            _run_sample_worlds,
                            next_prep[5],
                            next_prep[2],
                            next_prep[6],
                            next_prep[7],
                            next_prep[8],
                            next_prep[9],
                            next_prep[10],
                            next_prep[11],
                            next_prep[12],
                        )
                else:
                    cur_prep = _prep_cpu_wave(start)
                    ws = _run_sample_worlds(
                        cur_prep[5],
                        cur_prep[2],
                        cur_prep[6],
                        cur_prep[7],
                        cur_prep[8],
                        cur_prep[9],
                        cur_prep[10],
                        cur_prep[11],
                        cur_prep[12],
                    )
                inflight_cur = _enqueue_s1_wave(cur_prep, ws)
                if inflight_prev is not None:
                    _drain_s1_wave(inflight_prev)
                inflight_prev = inflight_cur
            if inflight_prev is not None:
                _drain_s1_wave(inflight_prev)
        finally:
            if pending_fut is not None:
                wait_futures((pending_fut,))

        # Pass 1c: Sample worlds directly for lw == 0 analytical roots (skip Stage-1 PrivQ).
        n_lw0_worlds = 0
        if n_lw0 > 0:
            has_bnet_sp = has_bnet_sp_all
            has_infonce_sp = has_infonce_sp_all
            has_enc_belief_sp = has_bnet_sp or has_infonce_sp
            lw0_g_all = hard_ids[lw0_h_ids]
            k_rec_lw = k2_w if oracle_s1_k1 else k1_w
            if has_enc_belief_sp:
                chunk_sz_lw = g_wave if has_bnet_sp else _INFONCE_G_BUCKETS[-1]
                k_sample_lw = k1_w if has_bnet_sp else k2_w
                def_count_lw = (
                    def_count
                    if has_bnet_sp
                    else (
                        0
                        if self.cfg.oracle_belief
                        else _resolve_defensive_count(
                            k2_w, float(self.cfg.opd_defensive_anchor_frac)
                        )
                    )
                )
                for lw_off in range(0, n_lw0, chunk_sz_lw):
                    h_sub_lw = lw0_h_ids[lw_off : lw_off + chunk_sz_lw]
                    g_sub_lw = hard_ids[h_sub_lw]
                    nr_lw = int(g_sub_lw.size)
                    if has_bnet_sp and nr_lw < g_wave:
                        w_ids_lw = np.concatenate(
                            [g_sub_lw, np.repeat(g_sub_lw[-1:], g_wave - nr_lw)]
                        ).astype(np.int32)
                    elif has_infonce_sp and (not has_bnet_sp):
                        b_ic_lw = _pick_infonce_g_bucket(nr_lw)
                        w_ids_lw = (
                            np.concatenate(
                                [g_sub_lw, np.repeat(g_sub_lw[-1:], b_ic_lw - nr_lw)]
                            ).astype(np.int32)
                            if nr_lw < b_ic_lw
                            else g_sub_lw.astype(np.int32)
                        )
                    else:
                        w_ids_lw = g_sub_lw.astype(np.int32)
                    self._s1_wave_seq += 1
                    lw_seed = (int(self.cfg.seed) ^ (self._s1_wave_seq * 0x9E3779B97F4A7C15)) & (
                        (1 << 64) - 1
                    )
                    if enc_on_dev:
                        assert enc_all is not None
                        dev_sh = self.sharding if self.sharding is not None else enc_all.sharding
                        (w_ids_d,) = _device_put_tuple((w_ids_lw,), dev_sh)
                        if b2w_l_on_dev:
                            enc_lw, b2w_l_lw = gather_enc_b2w_jit(enc_all, b2w_logits_all, w_ids_d)
                        else:
                            enc_lw = gather_enc_jit(enc_all, w_ids_d)
                            b2w_l_lw = (
                                None
                                if b2w_l_np is None
                                else np.ascontiguousarray(b2w_l_np[w_ids_lw])
                            )
                    else:
                        enc_lw = (
                            None
                            if enc_all is None
                            else np.ascontiguousarray(np.asarray(enc_all)[w_ids_lw])
                        )
                        b2w_l_lw = (
                            None if b2w_l_np is None else np.ascontiguousarray(b2w_l_np[w_ids_lw])
                        )
                    ws_lw = search_pool.sample_worlds(
                        np.ascontiguousarray(g_idx[w_ids_lw], dtype=np.int32),
                        k_sample_lw,
                        n_real=nr_lw,
                        k2_worlds=k2_w,
                        defensive_count=def_count_lw,
                        compute_dealin=False,
                        compute_ron_util=False,
                        encode_priv_extra=False,
                        b2_logit_bias=b2_bias,
                        oracle_belief=bool(self.cfg.oracle_belief),
                        seed=lw_seed,
                        tok_pub_128=np.ascontiguousarray(tok_pub_128[w_ids_lw]),
                        encoded=enc_lw,
                        b1_probs=None if b1_np is None else np.ascontiguousarray(b1_np[w_ids_lw]),
                        b2_wait_logits=b2w_l_lw,
                        b2_wait_probs=(
                            None if b2w_p_np is None else np.ascontiguousarray(b2w_p_np[w_ids_lw])
                        ),
                        b2_danger_logits=(
                            None if b2d_np is None else np.ascontiguousarray(b2d_np[w_ids_lw])
                        ),
                    )
                    use_ht_lw = use_unique_pps_sp and ("infonce_ess_frac" in ws_lw)
                    if "infonce_ess_frac" in ws_lw:
                        self.telemetry.record_infonce(np.asarray(ws_lw["infonce_ess_frac"])[:nr_lw])
                    wv_lw_all = (np.asarray(ws_lw["world_valid"])[:nr_lw] > 0).astype(np.uint8)
                    riichi_inv_tot += int(np.sum(wv_lw_all <= 0))
                    n_lw0_worlds += nr_lw * int(wv_lw_all.shape[1])
                    wv_lw_k2 = wv_lw_all[:, :k2_w]
                    ll_lw_k2 = np.ascontiguousarray(
                        ws_lw["log_lik_delta"][:nr_lw, :k2_w], dtype=np.float32
                    )
                    wn_lw, ess_lw, vf_lw = _compute_ess_bayes_weights_np(
                        ll_lw_k2,
                        wv_lw_k2,
                        float(self.cfg.target_ess_ratio),
                        bypass_ess_temper=use_ht_lw,
                    )
                    ess_hard[h_sub_lw] = ess_lw
                    for loc_i in range(nr_lw):
                        h_i = int(h_sub_lw[loc_i])
                        g_i = int(g_sub_lw[loc_i])
                        wn_pad = np.zeros((k_rec_lw,), dtype=np.float32)
                        wn_pad[:k2_w] = wn_lw[loc_i]
                        tau_i = float(oo_tau) if bool(oo_np[g_i]) else float(self.cfg.tau)
                        p2_records[h_i] = (
                            np.zeros((k_rec_lw, 32), dtype=np.float32),
                            wn_pad,
                            float(ess_lw[loc_i]),
                            float(vf_lw[loc_i]),
                            tau_i,
                        )
                        lw_h_list.append(h_i)
            else:
                self._s1_wave_seq += 1
                lw_seed = (int(self.cfg.seed) ^ (self._s1_wave_seq * 0x9E3779B97F4A7C15)) & (
                    (1 << 64) - 1
                )
                def_count_k2 = (
                    0
                    if self.cfg.oracle_belief
                    else _resolve_defensive_count(k2_w, float(self.cfg.opd_defensive_anchor_frac))
                )
                ws_lw = search_pool.sample_worlds(
                    np.ascontiguousarray(g_idx[lw0_g_all], dtype=np.int32),
                    k2_w,
                    n_real=n_lw0,
                    k2_worlds=k2_w,
                    defensive_count=def_count_k2,
                    compute_dealin=False,
                    compute_ron_util=False,
                    encode_priv_extra=False,
                    b2_logit_bias=b2_bias,
                    oracle_belief=bool(self.cfg.oracle_belief),
                    seed=lw_seed,
                    tok_pub_128=np.ascontiguousarray(tok_pub_128[lw0_g_all]),
                    encoded=None,
                    b1_probs=None if b1_np is None else np.ascontiguousarray(b1_np[lw0_g_all]),
                    b2_wait_logits=(
                        None if b2w_l_np is None else np.ascontiguousarray(b2w_l_np[lw0_g_all])
                    ),
                    b2_wait_probs=(
                        None if b2w_p_np is None else np.ascontiguousarray(b2w_p_np[lw0_g_all])
                    ),
                    b2_danger_logits=(
                        None if b2d_np is None else np.ascontiguousarray(b2d_np[lw0_g_all])
                    ),
                )
                use_ht_lw = use_unique_pps_sp and ("infonce_ess_frac" in ws_lw)
                if "infonce_ess_frac" in ws_lw:
                    self.telemetry.record_infonce(np.asarray(ws_lw["infonce_ess_frac"])[:n_lw0])
                wv_lw_k2 = (np.asarray(ws_lw["world_valid"])[:n_lw0, :k2_w] > 0).astype(np.uint8)
                ll_lw_k2 = np.ascontiguousarray(
                    ws_lw["log_lik_delta"][:n_lw0, :k2_w], dtype=np.float32
                )
                riichi_inv_tot += int(np.sum(wv_lw_k2 <= 0))
                n_lw0_worlds += n_lw0 * k2_w
                wn_lw, ess_lw, vf_lw = _compute_ess_bayes_weights_np(
                    ll_lw_k2,
                    wv_lw_k2,
                    float(self.cfg.target_ess_ratio),
                    bypass_ess_temper=use_ht_lw,
                )
                ess_hard[lw0_h_ids] = ess_lw
                for loc_i in range(n_lw0):
                    h_i = int(lw0_h_ids[loc_i])
                    g_i = int(lw0_g_all[loc_i])
                    wn_pad = np.zeros((k_rec_lw,), dtype=np.float32)
                    wn_pad[:k2_w] = wn_lw[loc_i]
                    tau_i = float(oo_tau) if bool(oo_np[g_i]) else float(self.cfg.tau)
                    p2_records[h_i] = (
                        np.zeros((k_rec_lw, 32), dtype=np.float32),
                        wn_pad,
                        float(ess_lw[loc_i]),
                        float(vf_lw[loc_i]),
                        tau_i,
                    )
                    lw_h_list.append(h_i)

        def _run_stage2_post_chunked(
            h_ids_arr: np.ndarray,
            sl_m_arr: np.ndarray,
            u_leaf_arr: np.ndarray,
            lat_arr: np.ndarray | None,
            ct_raw_arr: np.ndarray | None,
            q1_raw_arr: np.ndarray | None,
            *,
            dealin_bk_arr: np.ndarray | None = None,
            hero_top2_arr: np.ndarray | None = None,
            sashikomi_mask_arr: np.ndarray | None = None,
            tact_high_arr: np.ndarray | None = None,
            sigma_epi_val: float,
            mfmc_gamma_max_val: float,
            skip_stage1_val: bool = False,
        ) -> None:
            n_tot = int(h_ids_arr.size)
            if n_tot == 0:
                return
            if bool(self.cfg.host_stage2_post):
                g_all = hard_ids[h_ids_arr]
                q_all = np.stack([p2_records[int(hi)][0] for hi in h_ids_arr], axis=0)
                wn_all = np.stack([p2_records[int(hi)][1] for hi in h_ids_arr], axis=0)
                es_all = np.array([p2_records[int(hi)][2] for hi in h_ids_arr], dtype=np.float32)
                vf_all = np.array([p2_records[int(hi)][3] for hi in h_ids_arr], dtype=np.float32)
                tu_all = np.array([p2_records[int(hi)][4] for hi in h_ids_arr], dtype=np.float32)
                eq_all = None if eq_lg_hard_np is None else eq_lg_hard_np[h_ids_arr]
                ct_comb = (
                    ct_np[g_all]
                    if ct_raw_arr is None
                    else (ct_np[g_all] | np.asarray(ct_raw_arr, dtype=np.bool_))
                )
                k2_loc = int(u_leaf_arr.shape[1])
                q1_use = (
                    q_all[:, :k2_loc, :]
                    if (
                        q1_raw_arr is None
                        and (int(q_all.shape[1]) > k2_loc or float(mfmc_gamma_max_val) <= 0.0)
                    )
                    else q1_raw_arr
                )
                s2_np = _run_stage2_post_np(
                    lg_np[g_all],
                    lc_np[g_all],
                    q_all,
                    wn_all,
                    es_all,
                    vf_all,
                    shortlist_mask=sl_m_arr,
                    u_leaf=u_leaf_arr,
                    q_1ply=q1_use,
                    eq_logits=eq_all,
                    cert_bottom_mask=cb_np[g_all],
                    cert_top_mask=ct_comb,
                    desc_bk=desc_np[g_all],
                    leaf_latched=lat_arr,
                    dealin_probs_bk=dealin_bk_arr,
                    hero_top2_south=hero_top2_arr,
                    is_sashikomi=sashikomi_mask_arr,
                    is_tactical_high=tact_high_arr,
                    tau_opd=tu_all,
                    beta_eq=float(self.cfg.beta_mag),
                    c_q=float(self.cfg.c_q),
                    sigma_epi=float(sigma_epi_val),
                    welch_z0=float(self.cfg.welch_z0),
                    stage2_rollout_blend=float(self.cfg.stage2_rollout_blend),
                    mfmc_gamma_min=min(0.60, float(mfmc_gamma_max_val)),
                    mfmc_gamma_max=float(mfmc_gamma_max_val),
                    allow_self_eq=bool(self.cfg.allow_self_eq),
                    enable_safety_guard=bool(self.cfg.enable_safety_guard),
                    use_split_half_guard=bool(self.cfg.use_split_half_guard),
                    di_guard_delta=float(self.cfg.di_guard_delta),
                    di_guard_z_min=float(self.cfg.di_guard_z_min),
                    obscuro_k=obscuro_k,
                    obscuro_min_p=obscuro_min_p,
                    skip_stage1_privq=bool(skip_stage1_val),
                    **sparta_kw,
                    **guard_kw,
                )
                b_s2 = s2_np["best_action"]
                best_hard[h_ids_arr] = b_s2
                if obscuro_k > 0:
                    ov_hard[h_ids_arr] = (lc_np[g_all] >= 2) & (b_s2 != safe_prior[g_all])
                else:
                    ov_hard[h_ids_arr] = s2_np["override"]
                jen_hard[h_ids_arr] = s2_np["delta_jensen"]
                pur_hard[h_ids_arr] = s2_np["gamma"]
                if z_hard is not None:
                    z_hard[h_ids_arr] = s2_np["z_crn"]
                if q_s2_hard is not None:
                    q_s2_hard[h_ids_arr] = s2_np["q_completed"]
                if self.opd_shard_writer is not None:
                    self.opd_shard_writer.append(
                        tok_pub_128=tok_pub_128[g_all],
                        events_u32=events_u32[g_all],
                        event_lens=event_lens[g_all],
                        desc_bk=desc_np[g_all],
                        legal_counts=lc_np[g_all],
                        sigma_star=s2_np["sigma_star"],
                        q_completed=s2_np["q_completed"],
                        old_logits=lg_np[g_all],
                        override_mask=s2_np["override_mask"],
                        dq_gain=s2_np["dq_gain"],
                        gamma_purif=s2_np["gamma"],
                        delta_jensen=s2_np["delta_jensen"],
                        tok_ext_u16=(tok_ext_u16[g_all] if tok_ext_u16 is not None else None),
                        cand_feat_u16=(cand_feat_u16[g_all] if cand_feat_u16 is not None else None),
                    )
                    self.telemetry.opd_roots_dumped = self.opd_shard_writer.total_written
                    self.telemetry.opd_shards_written = self.opd_shard_writer.shards_written
                return

            esc_id_pad = np.arange(g_wave, dtype=np.int32)
            want_extra = self.opd_shard_writer is not None
            for s_off in range(0, n_tot, g_wave):
                e_off = min(n_tot, s_off + g_wave)
                m_n = e_off - s_off
                h_sub = h_ids_arr[s_off:e_off]
                g_sub = hard_ids[h_sub]
                q_sub = np.stack([p2_records[int(hi)][0] for hi in h_sub], axis=0)
                wn_sub = np.stack([p2_records[int(hi)][1] for hi in h_sub], axis=0)
                es_sub = np.array([p2_records[int(hi)][2] for hi in h_sub], dtype=np.float32)
                vf_sub = np.array([p2_records[int(hi)][3] for hi in h_sub], dtype=np.float32)
                tu_sub = np.array([p2_records[int(hi)][4] for hi in h_sub], dtype=np.float32)
                eq_sub = (
                    None if eq_lg_hard_np is None else _pad_to_gwave(eq_lg_hard_np[h_sub], g_wave)
                )
                lat_sub = (
                    None
                    if lat_arr is None
                    else _pad_to_gwave(np.asarray(lat_arr[s_off:e_off], dtype=np.bool_), g_wave)
                )
                ct_sub = (
                    None
                    if ct_raw_arr is None
                    else _pad_to_gwave(np.asarray(ct_raw_arr[s_off:e_off], dtype=np.bool_), g_wave)
                )
                q1_sub = (
                    None
                    if q1_raw_arr is None
                    else _pad_to_gwave(
                        np.asarray(q1_raw_arr[s_off:e_off], dtype=np.float32), g_wave
                    )
                )
                di_sub = (
                    None
                    if dealin_bk_arr is None
                    else _pad_to_gwave(
                        np.asarray(dealin_bk_arr[s_off:e_off], dtype=np.float32), g_wave
                    )
                )
                top2_sub = (
                    None
                    if hero_top2_arr is None
                    else _pad_to_gwave(
                        np.asarray(hero_top2_arr[s_off:e_off], dtype=np.bool_), g_wave
                    )
                )
                sash_sub = (
                    None
                    if sashikomi_mask_arr is None
                    else _pad_to_gwave(
                        np.asarray(sashikomi_mask_arr[s_off:e_off], dtype=np.bool_), g_wave
                    )
                )
                tact_sub = (
                    None
                    if tact_high_arr is None
                    else _pad_to_gwave(
                        np.asarray(tact_high_arr[s_off:e_off], dtype=np.bool_), g_wave
                    )
                )
                (
                    esc_pad_d,
                    lg_s2_d,
                    eq_s2_d,
                    lc_s2_d,
                    desc_s2_d,
                    q_s2_d,
                    wn_s2_d,
                    es_s2_d,
                    vf_s2_d,
                    cb_s2_d,
                    ct_s2_d,
                    tu_s2_d,
                    sl_s2_d,
                    u_s2_d,
                    lat_s2_d,
                    ct_raw_s2_d,
                    q1_raw_s2_d,
                    di_s2_d,
                    top2_s2_d,
                    sash_s2_d,
                    tact_s2_d,
                ) = _device_put_tuple(
                    (
                        esc_id_pad,
                        _pad_to_gwave(np.ascontiguousarray(lg_np[g_sub], dtype=np.float32), g_wave),
                        eq_sub,
                        _pad_to_gwave(np.ascontiguousarray(lc_np[g_sub], dtype=np.int32), g_wave),
                        _pad_to_gwave(np.ascontiguousarray(desc_np[g_sub], dtype=np.int8), g_wave),
                        _pad_to_gwave(q_sub, g_wave),
                        _pad_to_gwave(wn_sub, g_wave),
                        _pad_to_gwave(es_sub, g_wave),
                        _pad_to_gwave(vf_sub, g_wave),
                        _pad_to_gwave(np.ascontiguousarray(cb_np[g_sub], dtype=np.bool_), g_wave),
                        _pad_to_gwave(np.ascontiguousarray(ct_np[g_sub], dtype=np.bool_), g_wave),
                        _pad_to_gwave(tu_sub, g_wave),
                        _pad_to_gwave(np.asarray(sl_m_arr[s_off:e_off], dtype=np.bool_), g_wave),
                        _pad_to_gwave(
                            np.asarray(u_leaf_arr[s_off:e_off], dtype=np.float32), g_wave
                        ),
                        lat_sub,
                        ct_sub,
                        q1_sub,
                        di_sub,
                        top2_sub,
                        sash_sub,
                        tact_sub,
                    ),
                    self.sharding,
                )
                s2_host = jax.device_get(
                    stage2_post_jit(
                        esc_pad_d,
                        lg_s2_d,
                        eq_s2_d,
                        lc_s2_d,
                        desc_s2_d,
                        q_s2_d,
                        wn_s2_d,
                        es_s2_d,
                        vf_s2_d,
                        cb_s2_d,
                        ct_s2_d,
                        tu_s2_d,
                        sl_s2_d,
                        u_s2_d,
                        lat_s2_d,
                        ct_raw_s2_d,
                        q1_raw_s2_d,
                        di_s2_d,
                        top2_s2_d,
                        sash_s2_d,
                        tact_s2_d,
                        beta_mag=float(self.cfg.beta_mag),
                        c_q=float(self.cfg.c_q),
                        sigma_epi=float(sigma_epi_val),
                        welch_z0=float(self.cfg.welch_z0),
                        obscuro_k=obscuro_k,
                        obscuro_min_p=obscuro_min_p,
                        stage2_rollout_blend=float(self.cfg.stage2_rollout_blend),
                        mfmc_gamma_max=float(mfmc_gamma_max_val),
                        allow_self_eq=bool(self.cfg.allow_self_eq),
                        enable_safety_guard=bool(self.cfg.enable_safety_guard),
                        use_split_half_guard=bool(self.cfg.use_split_half_guard),
                        di_guard_delta=float(self.cfg.di_guard_delta),
                        di_guard_z_min=float(self.cfg.di_guard_z_min),
                        skip_stage1_privq=bool(skip_stage1_val),
                        return_extra=want_extra,
                        **sparta_kw,
                        **guard_kw,
                    )
                )
                b_s2 = np.asarray(s2_host[0][:m_n], dtype=np.int32)
                best_hard[h_sub] = b_s2
                ov_sub = (
                    (lc_np[g_sub] >= 2) & (b_s2 != safe_prior[g_sub])
                    if obscuro_k > 0
                    else np.asarray(s2_host[1][:m_n], dtype=np.bool_)
                )
                ov_hard[h_sub] = ov_sub
                jen_sub = np.asarray(s2_host[2][:m_n], dtype=np.float32)
                pur_sub = np.asarray(s2_host[3][:m_n], dtype=np.float32)
                jen_hard[h_sub] = jen_sub
                pur_hard[h_sub] = pur_sub
                if z_hard is not None:
                    z_hard[h_sub] = np.asarray(s2_host[4][:m_n], dtype=np.float32)
                q_comp_sub = np.asarray(s2_host[5][:m_n], dtype=np.float32)
                if q_s2_hard is not None:
                    q_s2_hard[h_sub] = q_comp_sub
                if self.opd_shard_writer is not None:
                    self.opd_shard_writer.append(
                        tok_pub_128=tok_pub_128[g_sub],
                        events_u32=events_u32[g_sub],
                        event_lens=event_lens[g_sub],
                        desc_bk=desc_np[g_sub],
                        legal_counts=lc_np[g_sub],
                        sigma_star=np.asarray(s2_host[6][:m_n], dtype=np.float32),
                        q_completed=q_comp_sub,
                        old_logits=lg_np[g_sub],
                        override_mask=np.asarray(s2_host[1][:m_n], dtype=np.bool_),
                        dq_gain=np.asarray(s2_host[7][:m_n], dtype=np.float32),
                        gamma_purif=pur_sub,
                        delta_jensen=jen_sub,
                        tok_ext_u16=(tok_ext_u16[g_sub] if tok_ext_u16 is not None else None),
                        cand_feat_u16=(cand_feat_u16[g_sub] if cand_feat_u16 is not None else None),
                    )
                    self.telemetry.opd_roots_dumped = self.opd_shard_writer.total_written
                    self.telemetry.opd_shards_written = self.opd_shard_writer.shards_written

        # Pass 2a: Single batched exact analytical lw <= lw_exact_max solver (sigma_epi=0.005,
        # mfmc_gamma_max=0.0 bypasses Stage-1 PrivQ CV noise on exact analytical lw==0 utilities!).
        n_lw_solved = 0
        lw_solved_set: set[int] = set()
        if lw_h_list and lw3_fn is not None:
            lw_h_arr = np.asarray(lw_h_list, dtype=np.int32)
            lw_g_all = hard_ids[lw_h_arr]
            lw3_res = lw3_fn(g_idx[lw_g_all], k2_w)
            lw3_active = np.asarray(lw3_res["is_active"], dtype=np.uint8) > 0
            if bool(np.any(lw3_active)):
                act_sub = np.flatnonzero(lw3_active)
                lw_solved_h = lw_h_arr[act_sub]
                lw_solved_g = hard_ids[lw_solved_h]
                n_lw_solved = int(lw_solved_h.size)
                lw_solved_set = set(lw_solved_h.tolist())
                if stage2_used_np is not None:
                    stage2_used_np[lw_solved_g] = True
                if is_lw_hard is not None:
                    is_lw_hard[lw_solved_h] = True
                if lat_frac_hard is not None:
                    lat_frac_hard[lw_solved_h] = 1.0
                sl_lw = valid_np[lw_solved_g] & (~cb_np[lw_solved_g])
                sl_lw = np.where(
                    np.any(sl_lw, axis=-1, keepdims=True), sl_lw, valid_np[lw_solved_g]
                )
                u_lw = np.asarray(lw3_res["action_util"], dtype=np.float32)[act_sub]
                lat_lw = np.ones(u_lw.shape, dtype=np.bool_)
                # PathB-P2-3: pass dealin_bk_arr + hero_top2_arr so strong_di_drop & risky_disc work on lw==0.
                deal_in_lw: np.ndarray | None = None
                if compute_dealin_fn is not None:
                    di_lw_res = compute_dealin_fn(g_idx[lw_solved_g], k2_w, compute_ron_util=False)
                    deal_in_lw = di_lw_res.get("deal_in_prob")
                elif fallback_di:
                    di_lw_rows = [
                        fallback_di.get(int(hi), (None, None, None))[0] for hi in lw_solved_h
                    ]
                    if all(r is not None for r in di_lw_rows):
                        deal_in_lw = np.stack(di_lw_rows, axis=0)  # type: ignore[arg-type]
                dealin_bk_lw = (
                    _map_dealin_to_bk_np(deal_in_lw, desc_np[lw_solved_g], lc_np[lw_solved_g])
                    if deal_in_lw is not None
                    else None
                )
                hero_top2_lw = (
                    _extract_hero_top2_south_np(tok_pub_128[lw_solved_g])
                    if dealin_bk_lw is not None
                    else None
                )
                if di_bk_hard is not None and dealin_bk_lw is not None:
                    di_bk_hard[lw_solved_h] = dealin_bk_lw
                _run_stage2_post_chunked(
                    lw_solved_h,
                    sl_lw,
                    u_lw,
                    lat_lw,
                    None,
                    None,
                    dealin_bk_arr=dealin_bk_lw,
                    hero_top2_arr=hero_top2_lw,
                    tact_high_arr=tact_high_np[lw_solved_g],
                    sigma_epi_val=0.005,
                    mfmc_gamma_max_val=0.0,
                    skip_stage1_val=True,
                )

        # Pass 2b: Single batched DealIn/V_GRP + single batched Stage-2 multi-style rollout
        # across ALL remaining escalated roots of the entire tick!
        esc_h_final = [hi for hi in esc_h_list if hi not in lw_solved_set]
        n_esc_tot = len(esc_h_final)
        n_sash_batch = 0
        if do_stage2_esc and n_esc_tot > 0:
            esc_h_arr = np.asarray(esc_h_final, dtype=np.int32)
            esc_g_ids = hard_ids[esc_h_arr]
            if stage2_used_np is not None:
                stage2_used_np[esc_g_ids] = True

            hero_rank_esc = _extract_hero_rank_np(tok_pub_128[esc_g_ids])
            deal_in_esc: np.ndarray | None = None
            rud_esc: np.ndarray | None = None
            rud5_esc: np.ndarray | None = None
            q_cv_ply0_esc: np.ndarray | None = None
            if need_dealin and compute_dealin_fn is not None:
                if use_rb_ply0:
                    # Share one exact CRN seed across K1 and K2 so ura-dora draws cancel cleanly
                    # on the overlapping 0..K2-1 worlds. Note: C++ `inject_worlds_priv_extra_and_dealin_batch`
                    # averages uniformly over `world_valid == 1` worlds (does not accept `w_norm`).
                    if not self._warned_rb_unweighted:
                        wn_chk = np.stack([p2_records[int(hi)][1] for hi in esc_h_arr], axis=0)
                        pos_w = wn_chk > np.float32(0.0)
                        n_pos = np.maximum(np.sum(pos_w, axis=-1, keepdims=True), 1).astype(
                            np.float32
                        )
                        unif_w = np.where(pos_w, np.float32(1.0) / n_pos, np.float32(0.0))
                        if float(np.max(np.abs(wn_chk - unif_w))) > 1.0e-3:
                            print(
                                "[eval-search-tpu] WARNING: --rao-blackwell-ply0-dealin uses "
                                "unweighted valid-world DealIn averages in C++, while escalated "
                                "roots have non-uniform Bayes/IS world weights.",
                                flush=True,
                            )
                            self._warned_rb_unweighted = True
                    self._rb_dealin_seq += 1
                    rb_seed = (int(self.cfg.seed) ^ (self._rb_dealin_seq * 0x632BE59BD9B4E019)) & (
                        (1 << 64) - 1
                    )
                    try:
                        di_k1 = compute_dealin_fn(
                            g_idx[esc_g_ids], k1_w, compute_ron_util=True, seed=rb_seed
                        )
                        di_k2 = compute_dealin_fn(
                            g_idx[esc_g_ids], k2_w, compute_ron_util=True, seed=rb_seed
                        )
                    except TypeError:
                        di_k1 = compute_dealin_fn(g_idx[esc_g_ids], k1_w, compute_ron_util=True)
                        di_k2 = compute_dealin_fn(g_idx[esc_g_ids], k2_w, compute_ron_util=True)
                    deal_in_esc = di_k1.get("deal_in_prob")
                    rud_esc = di_k1.get("ron_util_delta")
                    rud5_esc = di_k1.get("ron_util_delta_red5")
                    if "ron_util_delta" in di_k1 and "ron_util_delta" in di_k2:
                        rud_bk_k1 = _map_ron_util_to_bk_np(
                            di_k1["ron_util_delta"],
                            di_k1.get("ron_util_delta_red5"),
                            desc_np[esc_g_ids],
                            lc_np[esc_g_ids],
                        )
                        rud_bk_k2 = _map_ron_util_to_bk_np(
                            di_k2["ron_util_delta"],
                            di_k2.get("ron_util_delta_red5"),
                            desc_np[esc_g_ids],
                            lc_np[esc_g_ids],
                        )
                        q_cv_ply0_esc = (rud_bk_k1 - rud_bk_k2).astype(np.float32)
                else:
                    need_rud = bool(
                        self.cfg.enable_sashikomi_shortlist
                        and np.any(oo_np[esc_g_ids] & (hero_rank_esc <= 3))
                    )
                    di_res = compute_dealin_fn(g_idx[esc_g_ids], k2_w, compute_ron_util=need_rud)
                    deal_in_esc = di_res.get("deal_in_prob")
                    rud_esc = di_res.get("ron_util_delta")
                    rud5_esc = di_res.get("ron_util_delta_red5")
            elif need_dealin and fallback_di:
                di_rows = [fallback_di.get(int(hi), (None, None, None)) for hi in esc_h_arr]
                if all(r[0] is not None for r in di_rows):
                    deal_in_esc = np.stack([r[0] for r in di_rows], axis=0)  # type: ignore[arg-type]
                if all(r[1] is not None for r in di_rows):
                    rud_esc = np.stack([r[1] for r in di_rows], axis=0)  # type: ignore[arg-type]
                if all(r[2] is not None for r in di_rows):
                    rud5_esc = np.stack([r[2] for r in di_rows], axis=0)  # type: ignore[arg-type]

            sl_m = self._build_shortlist_mask(
                lg_np[esc_g_ids],
                q_bar_0_hard[esc_h_arr],
                lc_np[esc_g_ids],
                cb_np[esc_g_ids],
                desc_arr=desc_np[esc_g_ids],
                deal_in_prob=deal_in_esc,
                ron_util_delta=rud_esc,
                ron_util_delta_red5=rud5_esc,
                is_oorasu=oo_np[esc_g_ids],
                hero_rank=hero_rank_esc,
            )
            n_sash_batch = int(self._last_sashikomi_count)
            sash_mask_esc = np.zeros((n_esc_tot, 32), dtype=np.bool_)
            if n_sash_batch > 0:
                s_rows = np.flatnonzero(self._last_sashikomi_slot >= 0)
                sash_mask_esc[s_rows, self._last_sashikomi_slot[s_rows]] = True
            if sash_slot_hard is not None:
                sash_slot_hard[esc_h_arr] = self._last_sashikomi_slot
            dealin_bk_esc: np.ndarray | None = None
            hero_top2_esc: np.ndarray | None = None
            if deal_in_esc is not None:
                dealin_bk_esc = _map_dealin_to_bk_np(
                    deal_in_esc, desc_np[esc_g_ids], lc_np[esc_g_ids]
                )
                hero_top2_esc = _extract_hero_top2_south_np(tok_pub_128[esc_g_ids])
                if di_bk_hard is not None:
                    di_bk_hard[esc_h_arr] = dealin_bk_esc
            deep_esc_mask = oo_np[esc_g_ids] | (lw_est_np[esc_g_ids] <= 12)
            r2 = self.search_pool.rollout_shortlist(
                g_idx[esc_g_ids],
                sl_m,
                k2_w,
                int(self.cfg.rollout_depth),
                vgrp_oracle=self.vgrp_oracle,
                desc_bk=desc_np[esc_g_ids],
                legal_counts=lc_np[esc_g_ids],
                oorasu_rollout_depth=self.cfg.resolved_oorasu_rollout_depth(),
                deep_root_mask=deep_esc_mask,
                open_leaf_mode=self.cfg.open_leaf_mode,
                compact_active_lanes=bool(self.cfg.compact_active_lanes),
            )
            ct_raw = r2.get("cert_top_mask")
            q1_raw = r2.get("q_1ply")
            lat_raw = r2.get("leaf_latched")
            if lat_frac_hard is not None and lat_raw is not None:
                lat_b = np.asarray(lat_raw, dtype=np.bool_)
                sl_cnt = np.maximum(np.sum(sl_m, axis=-1), 1).astype(np.float32)
                lat_num = np.sum(lat_b & sl_m[:, None, :], axis=(1, 2)).astype(np.float32)
                lat_frac_hard[esc_h_arr] = lat_num / (float(max(1, int(lat_b.shape[1]))) * sl_cnt)
            u_leaf_s2 = np.asarray(r2["u_leaf"], dtype=np.float32)
            s2_mfmc_gamma_max = 0.0 if skip_s1 else 0.90
            if q_cv_ply0_esc is not None:
                # PathB-P1-3: Force mfmc_gamma_max=0.0 when Rao-Blackwell ply-0 deal-in CV is active
                # so double-counting with Stage-1 PrivQ MFMC CV is impossible.
                if s2_mfmc_gamma_max > 0.0:
                    s2_mfmc_gamma_max = 0.0
                    if not self._warned_rb_mfmc:
                        print(
                            "[eval-search-tpu] WARNING: --rao-blackwell-ply0-dealin forces "
                            "mfmc_gamma_max=0.0 to prevent Stage-1/ply-0 double-counting.",
                            flush=True,
                        )
                        self._warned_rb_mfmc = True
                wn_esc_s2 = np.stack([p2_records[int(hi)][1][:k2_w] for hi in esc_h_arr], axis=0)
                valid_w_s2 = wn_esc_s2 > np.float32(0.0)
                rud_masked = np.where(sl_m, q_cv_ply0_esc, np.float32(0.0))[:, None, :]
                u_leaf_s2 = np.where(
                    valid_w_s2[:, :, None], u_leaf_s2 + rud_masked, u_leaf_s2
                ).astype(np.float32)
            elif bool(self.cfg.rao_blackwell_ply0_dealin) and s2_mfmc_gamma_max > 0.0:
                s2_mfmc_gamma_max = 0.0
                if not self._warned_rb_mfmc:
                    print(
                        "[eval-search-tpu] WARNING: --rao-blackwell-ply0-dealin forces "
                        "mfmc_gamma_max=0.0 to prevent Stage-1/ply-0 double-counting.",
                        flush=True,
                    )
                    self._warned_rb_mfmc = True
            _run_stage2_post_chunked(
                esc_h_arr,
                sl_m,
                u_leaf_s2,
                lat_raw,
                ct_raw,
                q1_raw,
                dealin_bk_arr=dealin_bk_esc,
                hero_top2_arr=hero_top2_esc,
                sashikomi_mask_arr=sash_mask_esc,
                tact_high_arr=tact_high_np[esc_g_ids],
                sigma_epi_val=float(self.cfg.sigma_epi_s2),
                mfmc_gamma_max_val=s2_mfmc_gamma_max,
                skip_stage1_val=skip_s1,
            )
            if ct_raw is not None:
                cert_cand_hard[esc_h_arr] |= np.any(np.asarray(ct_raw), axis=-1)

        chosen[hard_ids] = best_hard
        cert_fired_hard = cert_cand_hard & (best_hard != raw_prior[hard_ids])
        self.telemetry.record_search_batch(
            n_searched=n_hard,
            n_tier1_resolved=n_hard - n_esc_tot - n_lw_solved,
            n_stage2=n_esc_tot,
            n_lw3=n_lw_solved,
            n_sashikomi=n_sash_batch,
            n_overrides=int(np.sum(ov_hard)),
            n_riichi_invalid=riichi_inv_tot,
            n_worlds_total=n_s1 * k1_s1 + n_lw0_worlds + n_skip_s1_worlds,
            ess_ratio_sum=float(np.sum(ess_hard.astype(np.float64))),
            jensen_gap_sum=float(np.sum(jen_hard.astype(np.float64))),
            purif_gamma_sum=float(np.sum(pur_hard.astype(np.float64))),
            n_cert_applied=int(np.sum(cert_fired_hard)),
        )
        if self.record_debug_meta:
            assert (
                stage2_used_np is not None
                and z_hard is not None
                and q_s2_hard is not None
                and lat_frac_hard is not None
                and di_bk_hard is not None
                and is_lw_hard is not None
                and sash_slot_hard is not None
            )
            dbg = _empty_debug_meta(bsz, lg_np, raw_prior, chosen, hard_np, stage2_used_np)
            h_rows = np.arange(n_hard, dtype=np.int32)
            base_h = np.clip(raw_prior[hard_ids], 0, 31)
            cand_h = np.clip(best_hard, 0, 31)
            dbg["q_s1_base"][hard_ids] = q_bar_0_hard[h_rows, base_h]
            dbg["q_s1_cand"][hard_ids] = q_bar_0_hard[h_rows, cand_h]
            dbg["q_s2_base"][hard_ids] = q_s2_hard[h_rows, base_h]
            dbg["q_s2_cand"][hard_ids] = q_s2_hard[h_rows, cand_h]
            dbg["z_crn"][hard_ids] = z_hard
            dbg["gamma"][hard_ids] = pur_hard
            dbg["latched_frac"][hard_ids] = lat_frac_hard
            dbg["di_base"][hard_ids] = di_bk_hard[h_rows, base_h]
            dbg["di_cand"][hard_ids] = di_bk_hard[h_rows, cand_h]
            dbg["is_lw"][hard_ids] = is_lw_hard
            dbg["is_sashikomi"][hard_ids] = (sash_slot_hard >= 0) & (best_hard == sash_slot_hard)
            self.last_batch_debug = dbg
        return chosen


def attach_search_telemetry(
    summary: dict[str, Any],
    cfg: SearchEvalConfig,
    telemetry: SearchTelemetryAccumulator,
    *,
    infonce_use_physics: bool = False,
    cand_rec_loops: int | None = None,
    s2_rollout_rec_loops: int | None = None,
) -> dict[str, Any]:
    """Merge P1-25 search telemetry & run metadata into a ClearML-compatible eval JSON dict."""
    t_dict = telemetry.to_dict()
    keys = (
        "cand_rec_loops",
        "s2_rollout_rec_loops",
        "loop_kl_exit_thr",
        "k1_worlds",
        "k_worlds",
        "shortlist_m",
        "dynamic_shortlist_m",
        "shortlist_slot3_min_pi",
        "rollout_depth",
        "oorasu_rollout_depth",
        "c_q",
        "tau",
        "beta_mag",
        "b2_logit_bias",
        "margin_thr",
        "margin_delta",
        "dedup_margin_gate",
        "s1_disagree_z_min",
        "stage2_rollout_blend",
        "sigma_epi_s1",
        "sigma_epi_s2",
        "welch_z0",
        "guard_z_min",
        "guard_min_pi",
        "guard_kan_min_pi",
        "guard_kan_z_min",
        "guard_blueprint_veto_pi",
        "guard_blueprint_veto_z",
        "di_guard_delta",
        "di_guard_z_min",
        "guard_mode",
        "sparta_dq_min",
        "sparta_dq_min_tactical",
        "sparta_z_min",
        "sparta_risky_di_dq_min",
        "sparta_risky_di_z_min",
        "wire_version",
        "opp_wire_version",
        "tactical_only",
        "skip_stage1_privq",
        "open_leaf_mode",
        "rollout_style_mode",
        "rollout_style_all_seats",
        "oracle_belief",
        "rao_blackwell_ply0_dealin",
        "compact_active_lanes",
        "host_stage2_post",
        "lw_exact_max",
        "skip_safe_early_s2",
        "allow_stage1_override",
        "allow_self_eq",
        "enable_safety_guard",
        "use_split_half_guard",
        "enable_sashikomi_shortlist",
        "enable_live_wall_le3_solver",
        "opd_defensive_anchor_frac",
        "apply_cert_bottom_0ply",
        "obscuro_topk",
        "obscuro_min_prob",
        "privq_ckpt",
        "vpub_ckpt",
        "eq_ckpt",
        "rollout_style_ckpts",
        "bnet_ckpt",
        "vgrp_ckpt",
        "infonce_rescorer_ckpt",
        "k_prop",
        "infonce_temp",
        "infonce_unique_pps",
        "infonce_min_ess_frac",
        "dump_opd_shards_out",
        "opd_shard_size",
    )
    meta = {f"search_{k}": getattr(cfg, k) for k in keys}
    meta["search_oorasu_tau"] = cfg.resolved_oorasu_tau()
    meta["search_resolved_b2_logit_bias"] = cfg.resolved_b2_logit_bias()
    meta["search_infonce_use_physics"] = bool(infonce_use_physics)
    meta["infonce_use_physics"] = bool(infonce_use_physics)
    eff_cand_k = int(cand_rec_loops) if cand_rec_loops is not None else int(cfg.cand_rec_loops)
    eff_s2_k = (
        int(s2_rollout_rec_loops)
        if s2_rollout_rec_loops is not None
        else (int(cfg.s2_rollout_rec_loops) if int(cfg.s2_rollout_rec_loops) > 0 else eff_cand_k)
    )
    meta["cand_rec_loops"] = eff_cand_k
    meta["s2_rollout_rec_loops"] = eff_s2_k
    return {**summary, **t_dict, "search_mode": cfg.search_mode, **meta, "search_telemetry": t_dict}


class _FlatPubSplitSpec(NamedTuple):
    b_loc: int
    mt: int
    mext_s: int
    n_ext_u32: int
    mcf_s: int
    n_cf_u32: int
    me: int
    max_ev: int
    md: int
    meta: int
    s_tail: int
    total_words: int
    vpub_bf16_end: int


class _FlatBootSplitSpec(NamedTuple):
    b_loc: int
    tp: int
    pe: int
    bext_s: int
    n_ext_u32: int
    ev: int
    max_ev: int
    meta: int
    s_tail: int
    total_words: int


def _slice_flat_pub_actor_views(
    flat_u32: np.ndarray, spec: _FlatPubSplitSpec, bf16_dtype: np.dtype[Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Slice 2 contiguous 1D views `(bf16_1d, tail_u32_1d)` (0 PJRT tile-pad, 0 bf16 bitcast)."""
    return (
        flat_u32[: spec.s_tail].view(bf16_dtype),
        flat_u32[spec.s_tail : spec.total_words],
    )


def _slice_flat_pub_vpub_views(
    flat_u32: np.ndarray, spec: _FlatPubSplitSpec, bf16_dtype: np.dtype[Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice strictly 1D V_pub views `(bf16_1d, ev_u32_1d, el_i32_1d)` (skips cand_feat & desc_bk)."""
    b = spec.b_loc
    return (
        flat_u32[: spec.vpub_bf16_end].view(bf16_dtype),
        flat_u32[spec.me : spec.me + b * spec.max_ev],
        flat_u32[spec.meta : spec.meta + b].view(np.int32),
    )


def _slice_flat_boot_views(
    flat_u32: np.ndarray, spec: _FlatBootSplitSpec, bf16_dtype: np.dtype[Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Slice 2 contiguous 1D views `(bf16_1d, tail_u32_1d)` from boot `flat_u32` (0 tile-pad)."""
    return (
        flat_u32[: spec.s_tail].view(bf16_dtype),
        flat_u32[spec.s_tail : spec.total_words],
    )


class _StagedRaggedWaveHost(NamedTuple):
    """Pre-packed pure-host ragged Stage-2 wave payload (zero `BeliefSearchPool` / `WorkPool` calls)."""

    pair_g_global: np.ndarray
    pair_cand_slots: np.ndarray
    pair_max_ply: np.ndarray
    bucket: int
    style_id: int
    pair_root_idx: np.ndarray
    sb_list: list[bytes]
    w_sub: np.ndarray
    wv_sub: np.ndarray
    pair_cand_actions: np.ndarray
    min_mp: int
    depth_eff: int
    has_mixed_depth: bool
    wave_seed: int
    dama_lane: np.ndarray
    has_dama: bool


class _StagedRectWaveHost(NamedTuple):
    """Pre-packed pure-host rectangular Stage-2 wave payload (zero `BeliefSearchPool` calls)."""

    sub_idx: np.ndarray
    bucket: int
    m_loc: int
    style_id: int
    sb_list: list[bytes]
    w_sub: np.ndarray
    wv_sub: np.ndarray
    cands: np.ndarray
    cand_slots: np.ndarray
    dama_lane: np.ndarray
    has_dama: bool
    wave_seed: int


def _prep_ragged_wave_host(
    pair_g_global: np.ndarray,
    pair_cand_slots: np.ndarray,
    pair_max_ply: np.ndarray,
    bucket: int,
    style_id: int,
    wave_seq: int,
    *,
    last_worlds: dict[int, tuple[bytes, np.ndarray, np.ndarray, np.ndarray]],
    slots: np.ndarray,
    dama_slot_mask: np.ndarray,
    k_worlds: int,
    base_s: int,
) -> _StagedRaggedWaveHost:
    """Gather worlds/actions/seeds for one ragged subwave purely on host (safe to overlap with TPU)."""
    uniq_g, inv_root = np.unique(pair_g_global, return_inverse=True)
    g_sub = int(uniq_g.size)
    pair_root_idx = np.ascontiguousarray(inv_root, dtype=np.int32)
    sb_list: list[bytes] = []
    w_sub = np.zeros((g_sub, k_worlds, 4, 37), dtype=np.uint8)
    wv_sub = np.zeros((g_sub, k_worlds), dtype=np.uint8)
    aids_sub = np.zeros((g_sub, 32), dtype=np.int32)
    for li, gi in enumerate(uniq_g.tolist()):
        sb, w_u8, wv_u8, aids = last_worlds[int(slots[gi])]
        sb_list.append(sb)
        if int(w_u8.shape[0]) == 1 and k_worlds > 1:
            w_sub[li] = np.broadcast_to(w_u8, (k_worlds, 4, 37))
            wv_sub[li] = np.broadcast_to(wv_u8, (k_worlds,))
        else:
            w_sub[li] = w_u8[:k_worlds]
            wv_sub[li] = wv_u8[:k_worlds]
        aids_sub[li] = aids
    pair_cand_actions = np.ascontiguousarray(
        aids_sub[pair_root_idx, pair_cand_slots], dtype=np.int32
    )
    min_mp = int(np.min(pair_max_ply))
    depth_eff = int(np.max(pair_max_ply))
    has_mixed_depth = min_mp < depth_eff
    wave_seed = (base_s + int(uniq_g[0]) * 1315423911 + int(wave_seq) * 0x9E3779B97F4A7C15) & (
        (1 << 64) - 1
    )
    dama_pair = dama_slot_mask[pair_g_global, pair_cand_slots]
    dama_lane = np.repeat(dama_pair, k_worlds).astype(np.bool_, copy=False)
    return _StagedRaggedWaveHost(
        pair_g_global=pair_g_global,
        pair_cand_slots=pair_cand_slots,
        pair_max_ply=pair_max_ply,
        bucket=int(bucket),
        style_id=int(style_id),
        pair_root_idx=pair_root_idx,
        sb_list=sb_list,
        w_sub=w_sub,
        wv_sub=wv_sub,
        pair_cand_actions=pair_cand_actions,
        min_mp=min_mp,
        depth_eff=depth_eff,
        has_mixed_depth=has_mixed_depth,
        wave_seed=wave_seed,
        dama_lane=dama_lane,
        has_dama=bool(np.any(dama_pair)),
    )


def _prep_rect_wave_host(
    sub_idx: np.ndarray,
    bucket: int,
    m_loc: int,
    style_id: int,
    *,
    last_worlds: dict[int, tuple[bytes, np.ndarray, np.ndarray, np.ndarray]],
    slots: np.ndarray,
    sl_m: np.ndarray,
    dama_slot_mask: np.ndarray,
    k_worlds: int,
    base_s: int,
) -> _StagedRectWaveHost:
    """Gather worlds/actions/seeds for one rectangular subwave purely on host."""
    gs = int(sub_idx.size)
    cands = np.full((gs, m_loc), -1, dtype=np.int32)
    cand_slots = np.zeros((gs, m_loc), dtype=np.int32)
    dama_cand = np.zeros((gs, m_loc), dtype=np.bool_)
    sb_list: list[bytes] = []
    w_sub = np.zeros((gs, k_worlds, 4, 37), dtype=np.uint8)
    wv_sub = np.zeros((gs, k_worlds), dtype=np.uint8)
    for li, gi in enumerate(sub_idx):
        sb, w_u8, wv_u8, aids = last_worlds[int(slots[gi])]
        sb_list.append(sb)
        if int(w_u8.shape[0]) == 1 and k_worlds > 1:
            w_sub[li] = np.broadcast_to(w_u8, (k_worlds, 4, 37))
            wv_sub[li] = np.broadcast_to(wv_u8, (k_worlds,))
        else:
            w_sub[li] = w_u8[:k_worlds]
            wv_sub[li] = wv_u8[:k_worlds]
        picks = np.flatnonzero(sl_m[gi])[:m_loc]
        for si, pk in enumerate(picks):
            pk_i = int(pk)
            cand_slots[li, si] = pk_i
            cands[li, si] = int(aids[pk_i])
            if bool(dama_slot_mask[int(gi), pk_i]):
                dama_cand[li, si] = True
    n_lanes = gs * m_loc * k_worlds
    dama_lane = (
        np.broadcast_to(dama_cand[:, :, None], (gs, m_loc, k_worlds)).reshape(n_lanes).copy()
    )
    wave_seed = (base_s + int(sub_idx[0]) * 1315423911) & ((1 << 64) - 1)
    return _StagedRectWaveHost(
        sub_idx=sub_idx,
        bucket=int(bucket),
        m_loc=int(m_loc),
        style_id=int(style_id),
        sb_list=sb_list,
        w_sub=w_sub,
        wv_sub=wv_sub,
        cands=cands,
        cand_slots=cand_slots,
        dama_lane=dama_lane,
        has_dama=bool(np.any(dama_cand)),
        wave_seed=wave_seed,
    )


class _AsyncStage2H2DPipeline:
    """Double-buffered / pipelined async H2D + TPU dispatch helper (bit-exact FIFO order).

    Overlaps chunk `i+1` host staging & `jax.device_put` behind active TPU evaluation of
    chunk `i` when an executor is supplied and `len(items) > 1`, falling back cleanly to
    zero-overhead inline execution for single chunks or synchronous mode.
    """

    def __init__(self, executor: ThreadPoolExecutor | None) -> None:
        self._exec = executor

    def run_pipelined(
        self,
        items: list[Any],
        make_stage_and_enqueue_fn: Callable[[Any], Callable[[], Any]],
        drain_fn: Callable[[Any, Any], None],
    ) -> None:
        """Execute `items` with 1-step-ahead async H2D/TPU overlap and exception-safe drain."""
        if not items:
            return
        use_async = (self._exec is not None) and (len(items) > 1)
        inflight: tuple[Any, Any] | None = None
        try:
            for item in items:
                runner = make_stage_and_enqueue_fn(item)
                if use_async:
                    assert self._exec is not None
                    cur_handle: Any = self._exec.submit(runner)
                else:
                    cur_handle = runner()
                if inflight is not None:
                    prev_item, prev_handle = inflight
                    inflight = None
                    prev_out = (
                        prev_handle.result() if isinstance(prev_handle, Future) else prev_handle
                    )
                    drain_fn(prev_item, prev_out)
                inflight = (item, cur_handle)
            if inflight is not None:
                prev_item, prev_handle = inflight
                inflight = None
                prev_out = prev_handle.result() if isinstance(prev_handle, Future) else prev_handle
                drain_fn(prev_item, prev_out)
        finally:
            if inflight is not None and isinstance(inflight[1], Future):
                wait_futures((inflight[1],))


class NativeBeliefSearchAdapter:
    """Adapter binding `_mahcu_tpu_ext.BeliefSearchPool` + `ExtEvalPool` to `DesignCSearchCoordinator`."""

    def __init__(
        self,
        mext: Any,
        eval_pool: Any,
        search_pool_cpp: Any,
        *,
        stage2_actor_fn: Callable[..., Any],
        stage2_boot_fn: Callable[..., Any] | None = None,
        actor_params: Any,
        privq_boot_params: Any = None,
        payoff: np.ndarray,
        sharding: Any,
        s2_cap: int = 512,
        s2_buckets: tuple[int, ...] | None = None,
        stage2_actor_flat_fn: Callable[..., Any] | None = None,
        stage2_actor_flat_jits: dict[int, Callable[..., Any]] | None = None,
        stage2_boot_flat_jits: dict[int, Callable[..., Any]] | None = None,
        stage2_vpub_fn: Callable[..., Any] | None = None,
        stage2_vpub_flat_jits: dict[int, Callable[..., Any]] | None = None,
        stage2_pub_split_specs: dict[int, _FlatPubSplitSpec] | None = None,
        stage2_boot_split_specs: dict[int, _FlatBootSplitSpec] | None = None,
        vpub_params: Any = None,
        style_actor_params: list[Any] | None = None,
        rollout_style_mode: str = "root",
        rollout_style_all_seats: bool = False,
        seed: int = 91000,
        bnet_sample_fn: Callable[..., Any] | None = None,
        bnet_params: Any = None,
        infonce_score_fn: Callable[..., Any] | None = None,
        infonce_params: Any = None,
        k_prop: int = 0,
        infonce_temp: float = 1.0,
        infonce_unique_pps: bool = False,
        infonce_min_ess_frac: float = 0.0,
        infonce_use_physics: bool = False,
        defensive_temp: float = _DEFENSIVE_WORLD_TEMP,
        vgrp_oracle: Any = None,
        open_leaf_mode: str = "privq",
        oracle_belief: bool = False,
        compact_active_lanes: bool = True,
        is_cpu_platform: bool | None = None,
        async_h2d: bool | None = None,
    ) -> None:
        self.mext = mext
        self.eval_pool = eval_pool
        self.sp = search_pool_cpp
        self.stage2_actor_fn = stage2_actor_fn
        self.stage2_actor_flat_fn = stage2_actor_flat_fn
        self.stage2_actor_flat_jits: dict[int, Callable[..., Any]] = dict(
            stage2_actor_flat_jits or {}
        )
        self.stage2_boot_flat_jits: dict[int, Callable[..., Any]] = dict(
            stage2_boot_flat_jits or {}
        )
        self.stage2_boot_fn = stage2_boot_fn
        self.stage2_vpub_fn = stage2_vpub_fn
        self.stage2_vpub_flat_jits: dict[int, Callable[..., Any]] = dict(
            stage2_vpub_flat_jits or {}
        )
        self._stage2_pub_split_specs: dict[int, _FlatPubSplitSpec] = dict(
            stage2_pub_split_specs or {}
        )
        self._stage2_boot_split_specs: dict[int, _FlatBootSplitSpec] = dict(
            stage2_boot_split_specs or {}
        )
        self._bf16_np_dtype: np.dtype[Any] | None = None
        self.vpub_params = actor_params if vpub_params is None else vpub_params
        self.actor_params = actor_params
        self.style_actor_params: list[Any] = list(style_actor_params or [])
        self.rollout_style_mode: str = str(rollout_style_mode)
        self.rollout_style_all_seats: bool = bool(rollout_style_all_seats)
        self.privq_boot_params = privq_boot_params
        self.payoff = np.asarray(payoff, dtype=np.float32)
        self.sharding = sharding
        self.s2_cap = int(s2_cap)
        self.sp_batch_size = int(getattr(search_pool_cpp, "batch_size", max(512, self.s2_cap)))
        if (
            stage2_actor_flat_fn is not None
            and self.sp_batch_size not in self.stage2_actor_flat_jits
        ):
            self.stage2_actor_flat_jits[self.sp_batch_size] = stage2_actor_flat_fn
        if s2_buckets is None:
            self.s2_buckets = _resolve_s2_buckets(self.s2_cap)
        else:
            filt = sorted({int(x) for x in s2_buckets if 0 < int(x) <= self.sp_batch_size})
            self.s2_buckets = tuple(filt) if filt else (self.s2_cap,)
        self.seed = int(seed)
        self.bnet_sample_fn = bnet_sample_fn
        self.bnet_params = bnet_params
        self.infonce_score_fn = infonce_score_fn
        self.infonce_params = infonce_params
        self.k_prop = int(k_prop)
        self.infonce_temp = float(infonce_temp)
        self.infonce_unique_pps = bool(infonce_unique_pps)
        self.infonce_min_ess_frac = float(infonce_min_ess_frac)
        self.infonce_use_physics = bool(infonce_use_physics)
        self.defensive_temp = float(defensive_temp)
        self.vgrp_oracle = vgrp_oracle
        self.open_leaf_mode = str(open_leaf_mode)
        self.oracle_belief = bool(oracle_belief)
        self.compact_active_lanes = bool(compact_active_lanes)
        if is_cpu_platform is None:
            dev_set = getattr(sharding, "device_set", None)
            self._is_cpu_platform = bool(
                dev_set and all(getattr(d, "platform", "") == "cpu" for d in dev_set)
            )
        else:
            self._is_cpu_platform = bool(is_cpu_platform)
        self._load_wave_supports_active_bucket: bool | None = None
        self._step_wave_supports_skip_hero: bool | None = None
        self._zeros_ban_dev: dict[int, Any] = {}
        self._async_h2d: bool = (
            bool(async_h2d)
            if async_h2d is not None
            else ((not self._is_cpu_platform) and (sharding is not None))
        )
        self._h2d_exec: ThreadPoolExecutor | None = None
        self._prep_exec: ThreadPoolExecutor | None = None
        self.active_cohort: int = 0
        self._call_seq: int = 0
        self._last_worlds: dict[int, tuple[bytes, np.ndarray, np.ndarray, np.ndarray]] = {}

    def _get_bf16_np_dtype(self) -> np.dtype[Any]:
        if self._bf16_np_dtype is None:
            import jax.numpy as jnp

            self._bf16_np_dtype = np.dtype(jnp.bfloat16)
        return self._bf16_np_dtype

    def _get_h2d_exec(self) -> ThreadPoolExecutor:
        if self._h2d_exec is None:
            self._h2d_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="s2-h2d")
        return self._h2d_exec

    def _get_prep_exec(self) -> ThreadPoolExecutor:
        if self._prep_exec is None:
            self._prep_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="s2-prep")
        return self._prep_exec

    def close(self) -> None:
        ex = getattr(self, "_h2d_exec", None)
        if ex is not None:
            self._h2d_exec = None
            ex.shutdown(wait=True)
        pex = getattr(self, "_prep_exec", None)
        if pex is not None:
            self._prep_exec = None
            pex.shutdown(wait=True)

    def __del__(self) -> None:
        if not sys.is_finalizing():
            self.close()

    def _get_zeros_ban_dev(self, bucket: int) -> Any:
        """Return pre-allocated device-resident all-False `ban_rii` mask of length `bucket`."""
        arr = self._zeros_ban_dev.get(bucket)
        if arr is None:
            import jax

            arr = jax.device_put(np.zeros((bucket,), dtype=np.bool_), self.sharding)
            self._zeros_ban_dev[bucket] = arr
        return arr

    def _score_worlds_infonce(
        self,
        enc_dev: Any,
        worlds_prop: np.ndarray,
        n_real: int,
        world_phys_u32: np.ndarray | None = None,
    ) -> np.ndarray:
        """Score `[n_real, k_prop, 4, 37]` proposal worlds via static-bucketed InfoNCE JIT."""
        import jax

        assert self.infonce_score_fn is not None and self.infonce_params is not None
        k_p = int(worlds_prop.shape[1])
        scores_out = np.zeros((n_real, k_p), dtype=np.float32)
        if n_real <= 0:
            return scores_out
        use_phys = bool(self.infonce_use_physics)
        if use_phys:
            if world_phys_u32 is None:
                raise ValueError("world_phys_u32 must be provided when infonce_use_physics=True")
            if (
                world_phys_u32.ndim != 4
                or int(world_phys_u32.shape[0]) < n_real
                or world_phys_u32.shape[1:] != (k_p, 3, 4)
            ):
                raise ValueError(
                    f"Expected world_phys_u32 shape ({n_real}, {k_p}, 3, 4), "
                    f"got {world_phys_u32.shape}"
                )
        enc_is_dev = isinstance(enc_dev, jax.Array)
        enc_host_full = None if enc_is_dev else np.asarray(enc_dev)
        max_b = _INFONCE_G_BUCKETS[-1]
        chunks = [(off, min(n_real, off + max_b)) for off in range(0, n_real, max_b)]
        ic_exec = self._get_h2d_exec() if (self._async_h2d and len(chunks) > 1) else None
        ic_pipe = _AsyncStage2H2DPipeline(ic_exec)

        def _make_ic_runner(span: tuple[int, int]) -> Callable[[], Any]:
            off, end = span
            m_n = end - off
            b_ic = _pick_infonce_g_bucket(m_n)
            w_sub = np.ascontiguousarray(worlds_prop[off:end], dtype=np.uint8)
            w_pad = _pad_to_gwave(w_sub, b_ic)
            phys_pad: np.ndarray | None = None
            if use_phys:
                assert world_phys_u32 is not None
                phys_sub = np.ascontiguousarray(world_phys_u32[off:end], dtype=np.uint32)
                if m_n < b_ic:
                    phys_pad = np.zeros((b_ic, k_p, 3, 4), dtype=np.uint32)
                    phys_pad[:m_n] = phys_sub
                else:
                    phys_pad = phys_sub
            if enc_is_dev:
                if off == 0 and end == n_real and int(enc_dev.shape[0]) == b_ic:
                    e_pad = enc_dev
                else:
                    e_sub = enc_dev[off:end]
                    if m_n < b_ic:
                        import jax.numpy as jnp

                        e_pad = jnp.concatenate(
                            [e_sub, jnp.repeat(e_sub[:1], b_ic - m_n, axis=0)], axis=0
                        )
                    else:
                        e_pad = e_sub

                def _run_ic_dev() -> Any:
                    assert self.infonce_score_fn is not None and self.infonce_params is not None
                    if use_phys:
                        assert phys_pad is not None
                        w_d, p_d = _device_put_tuple((w_pad, phys_pad), self.sharding)
                        sc_d = self.infonce_score_fn(self.infonce_params, e_pad, w_d, p_d)
                    else:
                        (w_d,) = _device_put_tuple((w_pad,), self.sharding)
                        sc_d = self.infonce_score_fn(self.infonce_params, e_pad, w_d)
                    _prefetch_d2h(sc_d)
                    return sc_d

                return _run_ic_dev

            assert enc_host_full is not None
            e_pad_h = _pad_to_gwave(np.ascontiguousarray(enc_host_full[off:end]), b_ic)

            def _run_ic_host() -> Any:
                assert self.infonce_score_fn is not None and self.infonce_params is not None
                if use_phys:
                    assert phys_pad is not None
                    e_d, w_d, p_d = _device_put_tuple((e_pad_h, w_pad, phys_pad), self.sharding)
                    sc_d = self.infonce_score_fn(self.infonce_params, e_d, w_d, p_d)
                else:
                    e_d, w_d = _device_put_tuple((e_pad_h, w_pad), self.sharding)
                    sc_d = self.infonce_score_fn(self.infonce_params, e_d, w_d)
                _prefetch_d2h(sc_d)
                return sc_d

            return _run_ic_host

        def _drain_ic_chunk(span: tuple[int, int], sc_d: Any) -> None:
            off, end = span
            scores_out[off:end] = np.asarray(jax.device_get(sc_d), dtype=np.float32)[: end - off]

        ic_pipe.run_pipelined(chunks, _make_ic_runner, _drain_ic_chunk)
        return scores_out

    def sample_worlds(
        self, game_indices: np.ndarray, k_worlds: int, **kwargs: Any
    ) -> dict[str, np.ndarray]:
        slots = np.asarray(game_indices, dtype=np.int32).reshape(-1)
        g_cnt = int(slots.size)
        n_real = max(0, min(int(kwargs.get("n_real", g_cnt)), g_cnt))
        k2_w = int(kwargs.get("k2_worlds", k_worlds))
        k2_store = min(k_worlds, max(1, k2_w))
        store_all_worlds = bool(kwargs.get("store_all_worlds", False))
        k_store = k_worlds if store_all_worlds else k2_store
        use_oracle = bool(kwargs.get("oracle_belief", self.oracle_belief))
        def_count = (
            0
            if use_oracle
            else (
                max(0, min(k_worlds - 1, int(kwargs.get("defensive_count", 0))))
                if k_worlds >= 2
                else 0
            )
        )
        compute_dealin = bool(kwargs.get("compute_dealin", True))
        compute_ron_util = bool(kwargs.get("compute_ron_util", compute_dealin))
        encode_priv_extra = bool(kwargs.get("encode_priv_extra", True))
        b2_logit_bias = float(kwargs.get("b2_logit_bias", 0.0))
        sb_list, act_ids_32 = self.eval_pool.get_hero_state_bytes_and_actions(
            self.active_cohort, slots
        )
        act_ids_np = np.asarray(act_ids_32, dtype=np.int32)
        b1_p = kwargs.get("b1_probs")
        b2_w_logits = kwargs.get("b2_wait_logits")
        b2_w_probs = kwargs.get("b2_wait_probs")
        tok_pub = kwargs.get("tok_pub_128")
        enc_dev = kwargs.get("encoded")
        priv_out = np.zeros((g_cnt, k_worlds, 39, 16), dtype=np.uint16)
        wvalid_out = np.zeros((g_cnt, k_worlds), dtype=np.uint8)
        ll_out = np.zeros((g_cnt, k_worlds), dtype=np.float32)
        dealin_out = np.zeros((g_cnt, 34), dtype=np.float32)
        rud_out = np.zeros((g_cnt, 34), dtype=np.float32)
        rud5_out = np.zeros((g_cnt, 3), dtype=np.float32)
        explicit_seed = kwargs.get("seed")
        if explicit_seed is not None:
            base_s = int(explicit_seed) & ((1 << 64) - 1)
        else:
            self._call_seq += 1
            base_s = (self.seed ^ (self._call_seq * 0x9E3779B97F4A7C15)) & ((1 << 64) - 1)
        nest_perm = None if use_oracle else _stratified_k1_to_k2_perm(k_worlds, k2_w, def_count)

        repair_batch_fn = getattr(self.mext, "repair_and_validate_riichi_worlds_batch", None)
        inject_batch_fn = getattr(self.mext, "inject_worlds_priv_extra_and_dealin_batch", None)
        sample_b1b2_batch_fn = getattr(self.mext, "sample_conserved_worlds_b1_b2_batch", None)
        extract_true_fn = getattr(self.mext, "extract_true_worlds_batch", None)

        use_bnet = (
            (not use_oracle)
            and self.bnet_sample_fn is not None
            and self.bnet_params is not None
            and enc_dev is not None
            and tok_pub is not None
        )
        if (
            (not use_oracle)
            and (not use_bnet)
            and self.infonce_score_fn is not None
            and self.k_prop <= k_worlds
        ):
            raise ValueError(
                f"InfoNCE rescorer requires k_prop > k_worlds "
                f"(got k_prop={self.k_prop}, k_worlds={k_worlds})"
            )
        use_infonce = (
            (not use_oracle)
            and (not use_bnet)
            and self.infonce_score_fn is not None
            and self.infonce_params is not None
            and self.k_prop > k_worlds
            and enc_dev is not None
        )
        infonce_ess_out: np.ndarray | None = None
        if n_real > 0:
            sb_real: list[bytes] = [bytes(sb_list[i]) for i in range(n_real)]
            if use_oracle:
                if extract_true_fn is None:
                    raise RuntimeError(
                        "--oracle-belief requires _mahcu_tpu_ext.extract_true_worlds_batch"
                    )
                tw = extract_true_fn(sb_real)
                w_true = np.asarray(tw["worlds_4x37"], dtype=np.uint8)
                if w_true.ndim == 3:
                    w_true = w_true[:, None, :, :]
                wv_true = np.asarray(tw["world_valid"], dtype=np.uint8)
                if wv_true.ndim == 1:
                    wv_true = wv_true[:, None]
                w_real = np.ascontiguousarray(
                    np.broadcast_to(w_true, (n_real, k_worlds, 4, 37)).copy(), dtype=np.uint8
                )
                wv_real = np.ascontiguousarray(
                    np.broadcast_to(wv_true, (n_real, k_worlds)).copy(), dtype=np.uint8
                )
                ll_real = np.zeros((n_real, k_worlds), dtype=np.float32)
            elif use_bnet:
                import jax

                assert self.bnet_sample_fn is not None and tok_pub is not None
                row_sums = np.zeros((g_cnt, 4), dtype=np.int32)
                col_sums = np.zeros((g_cnt, 37), dtype=np.int32)
                rii_masks = np.zeros((g_cnt,), dtype=np.int32)
                got_batch_meta = False
                if sample_b1b2_batch_fn is not None:
                    sw0_b = sample_b1b2_batch_fn(
                        self.sp,
                        sb_real,
                        K=0,
                        seed=base_s,
                    )
                    if "zone_sz" in sw0_b and "unseen_37" in sw0_b:
                        row_sums[:n_real] = np.asarray(sw0_b["zone_sz"], dtype=np.int32)
                        col_sums[:n_real] = np.asarray(sw0_b["unseen_37"], dtype=np.int32)
                        rii_masks[:n_real] = np.asarray(sw0_b["riichi_mask"], dtype=np.int32)
                        got_batch_meta = True
                if not got_batch_meta:
                    for i in range(n_real):
                        sw0 = self.mext.sample_conserved_worlds_b1_b2(
                            self.sp,
                            sb_real[i],
                            K=0,
                            seed=(base_s + i * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1),
                        )
                        row_sums[i] = np.asarray(sw0["zone_sz"], dtype=np.int32)
                        col_sums[i] = np.asarray(sw0["unseen_37"], dtype=np.int32)
                        rii_masks[i] = int(sw0["riichi_mask"])
                for i in range(n_real, g_cnt):
                    row_sums[i] = row_sums[n_real - 1]
                    col_sums[i] = col_sums[n_real - 1]
                    rii_masks[i] = rii_masks[n_real - 1]

                seed_u32 = np.uint32(base_s & 0xFFFFFFFF)
                enc_is_dev = isinstance(enc_dev, jax.Array)
                b2w_is_dev = isinstance(b2_w_logits, jax.Array)
                b2w_host = (
                    None
                    if b2w_is_dev
                    else (
                        np.zeros((g_cnt, 3, 34), dtype=np.float32)
                        if b2_w_logits is None
                        else np.ascontiguousarray(b2_w_logits, dtype=np.float32)
                    )
                )
                enc_host = None if enc_is_dev else np.ascontiguousarray(enc_dev)
                seed_d, tok_d, rs_d, cs_d, rii_d, enc_put, b2w_put = jax.device_put(
                    (
                        seed_u32,
                        np.ascontiguousarray(tok_pub),
                        row_sums,
                        col_sums,
                        rii_masks,
                        enc_host,
                        b2w_host,
                    ),
                    self.sharding,
                )
                enc_in = enc_dev if enc_is_dev else enc_put
                b2w_in = b2_w_logits if b2w_is_dev else b2w_put
                w_dev, ll_dev = self.bnet_sample_fn(
                    self.bnet_params,
                    seed_d,
                    enc_in,
                    tok_d,
                    rs_d,
                    cs_d,
                    b2w_in,
                    rii_d,
                )
                w_host, ll_host = jax.device_get((w_dev, ll_dev))
                w_all = np.asarray(w_host, dtype=np.uint8)
                ll_all = np.asarray(ll_host, dtype=np.float32)

                any_rii = bool(np.any(rii_masks[:n_real] != 0))
                gb_real = _extract_genbutsu_np(tok_pub[:n_real]) if any_rii else None

                if any_rii and repair_batch_fn is not None:
                    b1_rep = (
                        None
                        if b1_p is None
                        else np.ascontiguousarray(b1_p[:n_real], dtype=np.float32)
                    )
                    b2_rep = (
                        None
                        if b2_w_probs is None
                        else np.ascontiguousarray(b2_w_probs[:n_real], dtype=np.float32)
                    )
                    try:
                        rep = repair_batch_fn(
                            self.sp,
                            sb_real,
                            np.ascontiguousarray(w_all[:n_real], dtype=np.uint8),
                            genbutsu_3x34=(
                                None
                                if gb_real is None
                                else np.ascontiguousarray(gb_real, dtype=np.uint8)
                            ),
                            seed=base_s,
                            b1_probs=b1_rep,
                            b2_wait_probs=b2_rep,
                        )
                    except TypeError:
                        rep = repair_batch_fn(
                            self.sp,
                            sb_real,
                            np.ascontiguousarray(w_all[:n_real], dtype=np.uint8),
                            genbutsu_3x34=(
                                None
                                if gb_real is None
                                else np.ascontiguousarray(gb_real, dtype=np.uint8)
                            ),
                            seed=base_s,
                        )
                    w_real = np.ascontiguousarray(rep["worlds_4x37"], dtype=np.uint8)
                    wv_real = np.ascontiguousarray(rep["world_valid"], dtype=np.uint8)
                    fur_pen = np.asarray(rep["furiten_penalty"], dtype=np.float32)
                    ll_real = np.where(
                        wv_real > 0, np.clip(ll_all[:n_real] + fur_pen, -12.0, 12.0), 0.0
                    ).astype(np.float32)
                elif any_rii:
                    w_real = np.ascontiguousarray(w_all[:n_real], dtype=np.uint8)
                    wv_real = np.ones((n_real, k_worlds), dtype=np.uint8)
                    ll_real = np.array(ll_all[:n_real], dtype=np.float32, copy=True)
                    for i in range(n_real):
                        _apply_riichi_checks_to_worlds(
                            w_real[i],
                            wv_real[i],
                            ll_real[i],
                            int(rii_masks[i]),
                            None if gb_real is None else gb_real[i],
                            check_tenpai=True,
                        )
                        ll_real[i] = np.where(wv_real[i] > 0, np.clip(ll_real[i], -12.0, 12.0), 0.0)
                else:
                    w_real = np.ascontiguousarray(w_all[:n_real], dtype=np.uint8)
                    wv_real = np.ones((n_real, k_worlds), dtype=np.uint8)
                    ll_real = np.clip(ll_all[:n_real], -12.0, 12.0).astype(np.float32)
            else:
                k_samp = self.k_prop if use_infonce else k_worlds
                def_samp = (
                    (
                        0
                        if def_count == 0
                        else _resolve_defensive_count(
                            k_samp, float(def_count) / max(float(k_worlds), 1.0)
                        )
                    )
                    if use_infonce
                    else def_count
                )
                gb_real = None if tok_pub is None else _extract_genbutsu_np(tok_pub[:n_real])
                if sample_b1b2_batch_fn is not None:
                    b1_real = (
                        None
                        if b1_p is None
                        else np.ascontiguousarray(b1_p[:n_real], dtype=np.float32)
                    )
                    if b2_w_probs is not None:
                        b2_real: np.ndarray | None = np.ascontiguousarray(
                            b2_w_probs[:n_real], dtype=np.float32
                        )
                    elif b2_w_logits is not None:
                        b2_real = np.ascontiguousarray(
                            _sigmoid_np(b2_w_logits[:n_real]), dtype=np.float32
                        )
                    else:
                        b2_real = None
                    gb_u8 = (
                        None if gb_real is None else np.ascontiguousarray(gb_real, dtype=np.uint8)
                    )
                    try:
                        sw_b = sample_b1b2_batch_fn(
                            self.sp,
                            sb_real,
                            b1_real,
                            b2_real,
                            K=k_samp,
                            seed=base_s,
                            defensive_temp=self.defensive_temp,
                            defensive_count=def_samp,
                            genbutsu_3x34=gb_u8,
                            b2_logit_bias=b2_logit_bias,
                        )
                    except TypeError:
                        if b2_w_probs is None and b2_w_logits is not None and b2_logit_bias != 0.0:
                            b2_fb: np.ndarray | None = np.ascontiguousarray(
                                _sigmoid_np(
                                    np.asarray(b2_w_logits[:n_real], dtype=np.float32)
                                    + np.float32(b2_logit_bias)
                                ),
                                dtype=np.float32,
                            )
                        else:
                            b2_fb = _apply_b2_logit_bias_probs_np(b2_real, b2_logit_bias)
                        sw_b = sample_b1b2_batch_fn(
                            self.sp,
                            sb_real,
                            b1_real,
                            b2_fb,
                            K=k_samp,
                            seed=base_s,
                            defensive_temp=self.defensive_temp,
                            defensive_count=def_samp,
                            genbutsu_3x34=gb_u8,
                        )
                    w_real = np.ascontiguousarray(sw_b["worlds_4x37"], dtype=np.uint8)
                    wv_real = np.ascontiguousarray(sw_b["world_valid"], dtype=np.uint8)
                    ll_real = np.where(
                        wv_real > 0,
                        np.clip(np.asarray(sw_b["log_lik_delta"], dtype=np.float32), -12.0, 12.0),
                        0.0,
                    ).astype(np.float32)
                else:
                    w_real = np.zeros((n_real, k_samp, 4, 37), dtype=np.uint8)
                    wv_real = np.zeros((n_real, k_samp), dtype=np.uint8)
                    ll_real = np.zeros((n_real, k_samp), dtype=np.float32)
                    for i in range(n_real):
                        sb = sb_real[i]
                        r_seed = (base_s + i * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
                        b1_i = (
                            None
                            if b1_p is None
                            else np.ascontiguousarray(b1_p[i], dtype=np.float32)
                        )
                        if b2_w_probs is not None:
                            b2_i = _apply_b2_logit_bias_probs_np(
                                np.ascontiguousarray(b2_w_probs[i], dtype=np.float32), b2_logit_bias
                            )
                        elif b2_w_logits is not None:
                            b2_i = np.ascontiguousarray(
                                _sigmoid_np(
                                    np.asarray(b2_w_logits[i], dtype=np.float32)
                                    + np.float32(b2_logit_bias)
                                ),
                                dtype=np.float32,
                            )
                        else:
                            b2_i = None
                        sw = self.mext.sample_conserved_worlds_b1_b2(
                            self.sp,
                            sb,
                            b1_probs=b1_i,
                            b2_wait_probs=b2_i,
                            K=k_samp,
                            seed=r_seed,
                            defensive_temp=self.defensive_temp,
                            defensive_count=def_samp,
                        )
                        w_u8 = np.asarray(sw["worlds_4x37"], dtype=np.uint8)
                        wv_u8 = np.asarray(sw["world_valid"], dtype=np.uint8)
                        ll_i = _compute_b1_residual_bayes_ll(
                            w_u8,
                            wv_u8,
                            b1_i,
                            np.asarray(sw["zone_sz"], dtype=np.int32),
                            def_count=def_samp,
                            def_temp=self.defensive_temp,
                            riichi_mask=int(sw["riichi_mask"]),
                            genbutsu_3x34=None if gb_real is None else gb_real[i],
                        )
                        w_real[i] = w_u8
                        wv_real[i] = wv_u8
                        ll_real[i] = ll_i

                if use_infonce:
                    if self.infonce_use_physics:
                        phys_fn = getattr(self.mext, "compute_world_physics_batch", None)
                        if phys_fn is None:
                            raise RuntimeError(
                                "`_mahcu_tpu_ext.compute_world_physics_batch` missing in this "
                                "build (required by physics-augmented InfoNCE rescorer)."
                            )
                        phys_np = np.ascontiguousarray(
                            phys_fn(self.sp, sb_real, w_real, wv_real, True),
                            dtype=np.uint32,
                        )
                        scores_ic = self._score_worlds_infonce(
                            enc_dev, w_real, n_real, world_phys_u32=phys_np
                        )
                    else:
                        scores_ic = self._score_worlds_infonce(enc_dev, w_real, n_real)
                    w_real, wv_real, ll_real, infonce_ess_out = _infonce_systematic_resample_np(
                        w_real,
                        wv_real,
                        scores_ic,
                        k_worlds,
                        self.infonce_temp,
                        base_s ^ 0xA0761D6478BD642F,
                        unique_pps=self.infonce_unique_pps,
                        min_ess_frac=self.infonce_min_ess_frac,
                    )
                    if k_worlds > k2_w:
                        # Unbiased nested K1 -> K2 subsampling: shuffle valid worlds per root so
                        # `[:k2_w]` never truncates away tail/defensive worlds behind certainty-first
                        # Unique-PPS or systematic-resampling order while keeping Stage-1 invariant.
                        perm_rng = np.random.default_rng(
                            (base_s ^ 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
                        )
                        for r_i in range(n_real):
                            n_v_i = int(np.sum(wv_real[r_i] > 0))
                            if n_v_i > 1:
                                p_i = perm_rng.permutation(n_v_i)
                                w_real[r_i, :n_v_i] = w_real[r_i, p_i]
                                wv_real[r_i, :n_v_i] = wv_real[r_i, p_i]
                                ll_real[r_i, :n_v_i] = ll_real[r_i, p_i]
                    nest_perm = None

            if nest_perm is not None:
                w_real = np.ascontiguousarray(w_real[:, nest_perm], dtype=np.uint8)
                wv_real = np.ascontiguousarray(wv_real[:, nest_perm], dtype=np.uint8)
                ll_real = np.ascontiguousarray(ll_real[:, nest_perm], dtype=np.float32)

            wvalid_out[:n_real] = wv_real
            ll_out[:n_real] = ll_real
            if not encode_priv_extra and not compute_dealin and not compute_ron_util:
                for i in range(n_real):
                    self._last_worlds[int(slots[i])] = (
                        sb_real[i],
                        np.ascontiguousarray(w_real[i, :k_store], dtype=np.uint8),
                        np.ascontiguousarray(wv_real[i, :k_store], dtype=np.uint8),
                        act_ids_np[i].copy(),
                    )
            elif inject_batch_fn is not None:
                try:
                    inj_b = inject_batch_fn(
                        self.sp,
                        sb_real,
                        w_real,
                        wv_real,
                        seed=base_s ^ 0x517CC1B727220A95,
                        payoff=self.payoff,
                        compute_dealin=compute_dealin,
                        compute_ron_util=compute_ron_util,
                    )
                except TypeError:
                    inj_b = inject_batch_fn(
                        self.sp,
                        sb_real,
                        w_real,
                        wv_real,
                        seed=base_s ^ 0x517CC1B727220A95,
                        payoff=self.payoff,
                        compute_dealin=compute_dealin,
                    )
                priv_out[:n_real] = np.asarray(inj_b["priv_extra_u16"], dtype=np.uint16)
                dealin_out[:n_real] = np.asarray(inj_b["deal_in_prob"], dtype=np.float32)
                if "ron_util_delta" in inj_b:
                    rud_out[:n_real] = np.asarray(inj_b["ron_util_delta"], dtype=np.float32)
                if "ron_util_delta_red5" in inj_b:
                    rud5_out[:n_real] = np.asarray(inj_b["ron_util_delta_red5"], dtype=np.float32)
                for i in range(n_real):
                    self._last_worlds[int(slots[i])] = (
                        sb_real[i],
                        np.ascontiguousarray(w_real[i, :k_store], dtype=np.uint8),
                        np.ascontiguousarray(wv_real[i, :k_store], dtype=np.uint8),
                        act_ids_np[i].copy(),
                    )
            else:
                for i in range(n_real):
                    sb = sb_real[i]
                    r_seed = (base_s + i * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
                    w_u8 = np.ascontiguousarray(w_real[i], dtype=np.uint8)
                    wv_u8 = np.ascontiguousarray(wv_real[i], dtype=np.uint8)
                    inj = self.mext.inject_worlds_priv_extra_and_dealin(
                        self.sp,
                        sb,
                        w_u8,
                        wv_u8,
                        seed=r_seed ^ 0x517CC1B727220A95,
                        payoff=self.payoff,
                    )
                    priv_out[i] = np.asarray(inj["priv_extra_u16"], dtype=np.uint16)
                    dealin_out[i] = np.asarray(inj["deal_in_prob"], dtype=np.float32)
                    if "ron_util_delta" in inj:
                        rud_out[i] = np.asarray(inj["ron_util_delta"], dtype=np.float32)
                    if "ron_util_delta_red5" in inj:
                        rud5_out[i] = np.asarray(inj["ron_util_delta_red5"], dtype=np.float32)
                    self._last_worlds[int(slots[i])] = (
                        sb,
                        np.ascontiguousarray(w_u8[:k_store], dtype=np.uint8),
                        np.ascontiguousarray(wv_u8[:k_store], dtype=np.uint8),
                        act_ids_np[i].copy(),
                    )
            for i in range(n_real, g_cnt):
                priv_out[i] = priv_out[n_real - 1]
                wvalid_out[i] = wvalid_out[n_real - 1]
                ll_out[i] = ll_out[n_real - 1]
                dealin_out[i] = dealin_out[n_real - 1]
                rud_out[i] = rud_out[n_real - 1]
                rud5_out[i] = rud5_out[n_real - 1]
        ret_d: dict[str, np.ndarray] = {
            "priv_extra": priv_out,
            "log_lik_delta": ll_out,
            "world_valid": wvalid_out,
            "deal_in_prob": dealin_out,
            "ron_util_delta": rud_out,
            "ron_util_delta_red5": rud5_out,
        }
        if infonce_ess_out is not None:
            ret_d["infonce_ess_frac"] = infonce_ess_out
        return ret_d

    def eval_live_wall_le3(self, game_indices: np.ndarray, k_worlds: int) -> dict[str, np.ndarray]:
        """Evaluate exact C++ liveWall <= 3 Haitei / Keiten / Haitei-Zurashi solver."""
        lw3_fn = getattr(self.mext, "eval_live_wall_le3_batch", None)
        slots = np.asarray(game_indices, dtype=np.int32).reshape(-1)
        g_cnt = int(slots.size)
        if lw3_fn is None or g_cnt == 0:
            return {
                "is_active": np.zeros((g_cnt,), dtype=np.uint8),
                "action_util": np.zeros((g_cnt, k_worlds, 32), dtype=np.float32),
            }
        sb_list: list[bytes] = []
        w_sub = np.zeros((g_cnt, k_worlds, 4, 37), dtype=np.uint8)
        wv_sub = np.zeros((g_cnt, k_worlds), dtype=np.uint8)
        for li, gi in enumerate(slots):
            sb, w_u8, wv_u8, _ = self._last_worlds[int(gi)]
            sb_list.append(sb)
            if int(w_u8.shape[0]) == 1 and k_worlds > 1:
                w_sub[li] = np.broadcast_to(w_u8, (k_worlds, 4, 37))
                wv_sub[li] = np.broadcast_to(wv_u8, (k_worlds,))
            else:
                w_sub[li] = w_u8[:k_worlds]
                wv_sub[li] = wv_u8[:k_worlds]
        self._call_seq += 1
        return lw3_fn(
            self.sp,
            sb_list,
            w_sub,
            world_valid=wv_sub,
            seed=(self.seed ^ (self._call_seq * 0x2545F4914F6CDD1D)) & ((1 << 64) - 1),
            payoff=self.payoff,
        )

    def compute_dealin_batch(
        self,
        game_indices: np.ndarray,
        k_worlds: int,
        *,
        compute_ron_util: bool = True,
        seed: int | None = None,
    ) -> dict[str, np.ndarray]:
        """Compute DealIn & optional Oorasu V_GRP Ron utility delta ONLY on escalated roots x K2."""
        slots = np.asarray(game_indices, dtype=np.int32).reshape(-1)
        g_cnt = int(slots.size)
        if g_cnt == 0:
            return {
                "deal_in_prob": np.zeros((0, 34), dtype=np.float32),
                "ron_util_delta": np.zeros((0, 34), dtype=np.float32),
                "ron_util_delta_red5": np.zeros((0, 3), dtype=np.float32),
            }
        sb_list: list[bytes] = []
        w_sub = np.zeros((g_cnt, k_worlds, 4, 37), dtype=np.uint8)
        wv_sub = np.zeros((g_cnt, k_worlds), dtype=np.uint8)
        for li, gi in enumerate(slots):
            sb, w_u8, wv_u8, _ = self._last_worlds[int(gi)]
            sb_list.append(sb)
            if int(w_u8.shape[0]) == 1 and k_worlds > 1:
                w_sub[li] = np.broadcast_to(w_u8, (k_worlds, 4, 37))
                wv_sub[li] = np.broadcast_to(wv_u8, (k_worlds,))
            else:
                w_sub[li] = w_u8[:k_worlds]
                wv_sub[li] = wv_u8[:k_worlds]
        if seed is not None:
            base_s = int(seed) & ((1 << 64) - 1)
        else:
            self._call_seq += 1
            base_s = (self.seed ^ (self._call_seq * 0x632BE59BD9B4E019)) & ((1 << 64) - 1)
        inject_batch_fn = getattr(self.mext, "inject_worlds_priv_extra_and_dealin_batch", None)
        if inject_batch_fn is not None:
            try:
                inj_b = inject_batch_fn(
                    self.sp,
                    sb_list,
                    w_sub,
                    wv_sub,
                    seed=base_s,
                    payoff=self.payoff,
                    compute_dealin=True,
                    compute_ron_util=bool(compute_ron_util),
                    encode_priv_extra=False,
                )
            except TypeError:
                try:
                    inj_b = inject_batch_fn(
                        self.sp,
                        sb_list,
                        w_sub,
                        wv_sub,
                        seed=base_s,
                        payoff=self.payoff,
                        compute_dealin=True,
                        compute_ron_util=bool(compute_ron_util),
                    )
                except TypeError:
                    inj_b = inject_batch_fn(
                        self.sp,
                        sb_list,
                        w_sub,
                        wv_sub,
                        seed=base_s,
                        payoff=self.payoff,
                        compute_dealin=True,
                    )
            return {
                "deal_in_prob": np.asarray(inj_b["deal_in_prob"], dtype=np.float32),
                "ron_util_delta": (
                    np.asarray(inj_b["ron_util_delta"], dtype=np.float32)
                    if "ron_util_delta" in inj_b
                    else np.zeros((g_cnt, 34), dtype=np.float32)
                ),
                "ron_util_delta_red5": (
                    np.asarray(inj_b["ron_util_delta_red5"], dtype=np.float32)
                    if "ron_util_delta_red5" in inj_b
                    else np.zeros((g_cnt, 3), dtype=np.float32)
                ),
            }
        dealin_out = np.zeros((g_cnt, 34), dtype=np.float32)
        rud_out = np.zeros((g_cnt, 34), dtype=np.float32)
        rud5_out = np.zeros((g_cnt, 3), dtype=np.float32)
        for i in range(g_cnt):
            r_seed = (base_s + i * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
            inj = self.mext.inject_worlds_priv_extra_and_dealin(
                self.sp,
                sb_list[i],
                w_sub[i],
                wv_sub[i],
                seed=r_seed,
                payoff=self.payoff,
            )
            dealin_out[i] = np.asarray(inj["deal_in_prob"], dtype=np.float32)
            if "ron_util_delta" in inj:
                rud_out[i] = np.asarray(inj["ron_util_delta"], dtype=np.float32)
            if "ron_util_delta_red5" in inj:
                rud5_out[i] = np.asarray(inj["ron_util_delta_red5"], dtype=np.float32)
        return {
            "deal_in_prob": dealin_out,
            "ron_util_delta": rud_out,
            "ron_util_delta_red5": rud5_out,
        }

    def rollout_shortlist(
        self,
        game_indices: np.ndarray,
        shortlist_mask: np.ndarray,
        k_worlds: int,
        rollout_depth: int,
        **kwargs: Any,
    ) -> dict[str, np.ndarray]:
        import jax

        desc_bk_roots = kwargs.get("desc_bk")
        lc_roots = kwargs.get("legal_counts")
        oo_depth = int(kwargs.get("oorasu_rollout_depth", rollout_depth))
        deep_raw = kwargs.get("deep_root_mask")
        deep_mask: np.ndarray | None = (
            None if deep_raw is None else np.asarray(deep_raw, dtype=np.bool_).reshape(-1)
        )
        open_leaf_mode = str(kwargs.get("open_leaf_mode", self.open_leaf_mode))
        compact_active_lanes = bool(kwargs.get("compact_active_lanes", self.compact_active_lanes))
        vgrp_oracle = kwargs.get("vgrp_oracle", self.vgrp_oracle)
        slots = np.asarray(game_indices, dtype=np.int32).reshape(-1)
        sl_m = np.asarray(shortlist_mask, dtype=np.bool_)
        g_cnt = int(slots.size)
        u_leaf = np.zeros((g_cnt, k_worlds, 32), dtype=np.float32)
        leaf_latched = np.zeros((g_cnt, k_worlds, 32), dtype=np.bool_)
        if g_cnt == 0 or (rollout_depth <= 0 and oo_depth <= 0):
            return {"u_leaf": u_leaf, "leaf_latched": leaf_latched}

        # Precompute per-root tenpai-preserving Dama candidate slots (root has legal Riichi &
        # shortlist slot is a non-Riichi DISCARD/TSUMOGIRI matching a legal Riichi discard face).
        dama_slot_mask = np.zeros((g_cnt, 32), dtype=np.bool_)
        if desc_bk_roots is not None and lc_roots is not None:
            desc_r = np.asarray(desc_bk_roots, dtype=np.int8)
            lc_r = np.asarray(lc_roots, dtype=np.int32)
            valid_r = np.arange(32, dtype=np.int32)[None, :] < lc_r[:, None]
            kind_r = desc_r[:, :, _DESC_COL_KIND].astype(np.int32)
            face_r = desc_r[:, :, _DESC_COL_PRIMARY_FACE].astype(np.int32)
            decl_r = desc_r[:, :, _DESC_COL_DECLARE_RIICHI].astype(np.int32)
            is_rii_r = valid_r & ((kind_r == _KIND_RIICHI_DISCARD) | (decl_r > 0))
            has_rii_r = np.any(is_rii_r, axis=-1)
            if bool(np.any(has_rii_r)):
                matches_rii_f = np.any(
                    is_rii_r[:, None, :]
                    & (face_r[:, None, :] >= 0)
                    & (face_r[:, :, None] == face_r[:, None, :]),
                    axis=2,
                )
                is_non_rii_disc = (
                    valid_r
                    & ((kind_r == _KIND_DISCARD) | (kind_r == _KIND_TSUMOGIRI))
                    & (decl_r <= 0)
                )
                dama_slot_mask = has_rii_r[:, None] & is_non_rii_disc & matches_rii_f

        # H6 + S2 + PathB-P0-3 + SOL-Fix #2: When BeliefSearchPool exposes load_stage2_wave_ragged,
        # pack ragged (root, cand_action, max_ply) pairs grouped ONLY by style_id (never splitting
        # by m_g or mixed positive depths); fall back cleanly to rectangular waves for legacy mocks.
        self._call_seq += 1
        base_s = (self.seed ^ (self._call_seq * 0x517CC1B727220A95)) & ((1 << 64) - 1)
        m_per_root = np.sum(sl_m, axis=-1).astype(np.int32)
        distinct_m = sorted({int(x) for x in m_per_root.tolist() if int(x) > 0})
        if not distinct_m:
            return {"u_leaf": u_leaf, "leaf_latched": leaf_latched}
        n_styles = len(self.style_actor_params)
        use_world_styles = (n_styles > 0) and (self.rollout_style_mode == "world")
        use_root_styles = (n_styles > 0) and (self.rollout_style_mode == "root")
        kw_style_map = _build_world_style_map(k_worlds, n_styles) if use_world_styles else None
        n_all_styles = 1 + n_styles
        root_style_ids = (
            (np.arange(g_cnt, dtype=np.int32) % n_all_styles)
            if use_root_styles
            else np.zeros((g_cnt,), dtype=np.int32)
        )
        use_deep_split = (
            deep_mask is not None and int(deep_mask.shape[0]) == g_cnt and oo_depth != rollout_depth
        )
        has_ragged_load = hasattr(self.sp, "load_stage2_wave_ragged")
        count_steppable_fn = getattr(self.sp, "count_steppable_active", None)
        count_nonhero_fn = getattr(self.sp, "count_nonhero_active", None)

        pending_rect: deque[tuple[np.ndarray, int, int, int]] = deque()
        pending_ragged: deque[tuple[np.ndarray, np.ndarray, np.ndarray, int, int]] = deque()
        if has_ragged_load:
            p_g_l: list[int] = []
            p_cs_l: list[int] = []
            p_mp_l: list[int] = []
            p_st_l: list[int] = []
            for gi in range(g_cnt):
                picks = np.flatnonzero(sl_m[gi])
                if picks.size == 0:
                    continue
                mp_g = (
                    oo_depth
                    if (
                        deep_mask is not None
                        and int(deep_mask.shape[0]) == g_cnt
                        and bool(deep_mask[gi])
                    )
                    else int(rollout_depth)
                )
                st_g = int(root_style_ids[gi]) if use_root_styles else 0
                for pk in picks.tolist():
                    p_g_l.append(gi)
                    p_cs_l.append(int(pk))
                    p_mp_l.append(mp_g)
                    p_st_l.append(st_g)
            if p_g_l:
                ragged_waves = _plan_s2_ragged_waves(
                    np.asarray(p_g_l, dtype=np.int32),
                    np.asarray(p_cs_l, dtype=np.int32),
                    np.asarray(p_mp_l, dtype=np.int32),
                    np.asarray(p_st_l, dtype=np.int32),
                    k_worlds,
                    self.s2_cap,
                    self.s2_buckets,
                )
                pending_ragged.extend(ragged_waves)
        else:
            planned: list[tuple[np.ndarray, int, int, int]] = []
            for m_g in distinct_m:
                grp_idx = np.flatnonzero(m_per_root == m_g).astype(np.int32)
                if use_deep_split:
                    assert deep_mask is not None
                    is_d = deep_mask[grp_idx]
                    sub_groups: tuple[np.ndarray, ...] = (grp_idx[~is_d], grp_idx[is_d])
                else:
                    sub_groups = (grp_idx,)
                for sg_idx in sub_groups:
                    if sg_idx.size == 0:
                        continue
                    style_iter = range(n_all_styles) if use_root_styles else (0,)
                    for s_id in style_iter:
                        st_idx = (
                            sg_idx[root_style_ids[sg_idx] == s_id] if use_root_styles else sg_idx
                        )
                        if st_idx.size == 0:
                            continue
                        grp_waves = _plan_s2_subwaves(
                            int(st_idx.size), k_worlds * m_g, self.s2_cap, self.s2_buckets
                        )
                        for sub_loc, bucket in grp_waves:
                            planned.append((st_idx[sub_loc], bucket, m_g, int(s_id)))
            pending_rect.extend(planned)

        active_slots: list[dict[str, Any] | None] = [None, None]
        in_flight: deque[int] = deque()
        ragged_wave_seq = 0
        prefetched_wave: tuple[str, Future[Any]] | None = None

        has_pack_pub = hasattr(self.sp, "pack_slot_flat_pub_u32")
        has_pack_pub_idx = hasattr(self.sp, "pack_slot_flat_pub_indexed_u32")
        has_pack_boot = hasattr(self.sp, "pack_slot_flat_boot_u32")
        has_pack_boot_idx = getattr(self.sp, "pack_slot_flat_boot_indexed_u32", None) is not None
        h2d_exec = self._get_h2d_exec() if self._async_h2d else None
        prep_exec = (
            self._get_prep_exec()
            if (self._async_h2d and (len(pending_ragged) + len(pending_rect)) > 1)
            else None
        )
        bf16_dtype = (
            self._get_bf16_np_dtype()
            if (self._stage2_pub_split_specs or self._stage2_boot_split_specs)
            else None
        )

        def _has_pending_waves() -> bool:
            return (prefetched_wave is not None) or bool(pending_ragged) or bool(pending_rect)

        def _should_overlap_h2d() -> bool:
            return (h2d_exec is not None) and ((len(in_flight) > 0) or _has_pending_waves())

        def _resolve_fut(obj: Any) -> Any:
            return obj.result() if isinstance(obj, Future) else obj

        def _submit_or_run(fn: Callable[[], Any]) -> Any:
            if _should_overlap_h2d():
                assert h2d_exec is not None
                return h2d_exec.submit(fn)
            return fn()

        def _scatter_leaf(st: dict[str, Any], leaf_u: np.ndarray, lat_f: np.ndarray) -> None:
            if st.get("is_ragged"):
                pair_g = st["pair_g_global"]
                pair_cs = st["pair_cand_slots"]
                n_p = int(pair_g.size)
                if n_p > 0:
                    u_leaf[pair_g, :, pair_cs] = leaf_u.reshape(n_p, k_worlds)
                    leaf_latched[pair_g, :, pair_cs] = lat_f.reshape(n_p, k_worlds)
                return
            sub_idx = st["sub_idx"]
            m_loc = int(st["m_sh"])
            cands = st["cands"]
            cand_slots = st["cand_slots"]
            leaf_3d = leaf_u.reshape(int(sub_idx.size), m_loc, k_worlds)
            lat_3d = lat_f.reshape(int(sub_idx.size), m_loc, k_worlds)
            v_li, v_si = np.nonzero(cands >= 0)
            if v_li.size > 0:
                u_leaf[sub_idx[v_li], :, cand_slots[v_li, v_si]] = leaf_3d[v_li, v_si, :]
                leaf_latched[sub_idx[v_li], :, cand_slots[v_li, v_si]] = lat_3d[v_li, v_si, :]

        def _make_flat_actor_runner(
            flat_fn: Callable[..., Any],
            params_obj: Any,
            bucket: int,
            flat_np: np.ndarray,
            ban_rii: np.ndarray | None,
        ) -> Callable[[], Any]:
            pub_spec = self._stage2_pub_split_specs.get(bucket)
            if pub_spec is not None:
                assert bf16_dtype is not None
                views = _slice_flat_pub_actor_views(flat_np, pub_spec, bf16_dtype)
                if ban_rii is None:
                    ban_d = self._get_zeros_ban_dev(bucket)

                    def _run_split_noban() -> Any:
                        dev_v = jax.device_put(views, self.sharding)
                        fut = flat_fn(params_obj, ban_d, *dev_v)
                        _prefetch_d2h(fut)
                        return fut

                    return _run_split_noban
                ban_np = np.ascontiguousarray(ban_rii, dtype=np.bool_)

                def _run_split_ban() -> Any:
                    dev_all = jax.device_put((*views, ban_np), self.sharding)
                    fut = flat_fn(params_obj, dev_all[-1], *dev_all[:-1])
                    _prefetch_d2h(fut)
                    return fut

                return _run_split_ban
            if ban_rii is None:
                ban_d = self._get_zeros_ban_dev(bucket)

                def _run_legacy_noban() -> Any:
                    flat_d = jax.device_put(flat_np, self.sharding)
                    fut = flat_fn(params_obj, flat_d, ban_d)
                    _prefetch_d2h(fut)
                    return fut

                return _run_legacy_noban
            ban_np = np.ascontiguousarray(ban_rii, dtype=np.bool_)

            def _run_legacy_ban() -> Any:
                flat_d, ban_d = jax.device_put((flat_np, ban_np), self.sharding)
                fut = flat_fn(params_obj, flat_d, ban_d)
                _prefetch_d2h(fut)
                return fut

            return _run_legacy_ban

        def _prep_single_style_actor_call(
            slot_id: int,
            bucket: int,
            params_obj: Any,
            lane_idx: np.ndarray | None = None,
            *,
            ban_rii: np.ndarray | None = None,
            copy_buf: bool = False,
        ) -> Callable[[], Any]:
            flat_fn = self.stage2_actor_flat_jits.get(bucket)
            if lane_idx is not None:
                if flat_fn is not None and has_pack_pub_idx:
                    flat_u32 = self.sp.pack_slot_flat_pub_indexed_u32(slot_id, lane_idx, bucket)
                    flat_np = np.array(flat_u32, copy=True) if copy_buf else np.asarray(flat_u32)
                    return _make_flat_actor_runner(flat_fn, params_obj, bucket, flat_np, ban_rii)
                sv = self.sp.get_slot_views(slot_id)
                n_s = int(lane_idx.size)
                pad_idx = (
                    np.concatenate([lane_idx, np.zeros((bucket - n_s,), dtype=np.int32)])
                    if n_s < bucket
                    else lane_idx
                )
                has_sv_v73 = ("tok_ext_u16" in sv) and ("cand_feat_u16" in sv)
                if ban_rii is None:
                    s2_raw_i: tuple[np.ndarray, ...] = (
                        np.asarray(sv["tok_pub_u16"])[pad_idx],
                        np.asarray(sv["events_u32"])[pad_idx],
                        np.asarray(sv["event_lens"], dtype=np.int32)[pad_idx],
                        np.asarray(sv["desc_bk"])[pad_idx],
                        np.maximum(np.asarray(sv["legal_counts"], dtype=np.int32)[pad_idx], 1),
                    )
                    if has_sv_v73:
                        s2_raw_i = s2_raw_i + (
                            np.asarray(sv["tok_ext_u16"])[pad_idx],
                            np.asarray(sv["cand_feat_u16"])[pad_idx],
                        )
                    ban_d = self._get_zeros_ban_dev(bucket)

                    def _run_idx_sv_noban() -> Any:
                        s2_dev_i = jax.device_put(s2_raw_i, self.sharding)
                        fut = (
                            self.stage2_actor_fn(
                                params_obj, *s2_dev_i[:5], ban_d, s2_dev_i[5], s2_dev_i[6]
                            )
                            if has_sv_v73
                            else self.stage2_actor_fn(params_obj, *s2_dev_i, ban_d)
                        )
                        _prefetch_d2h(fut)
                        return fut

                    return _run_idx_sv_noban
                s2_raw_ib: tuple[np.ndarray, ...] = (
                    np.asarray(sv["tok_pub_u16"])[pad_idx],
                    np.asarray(sv["events_u32"])[pad_idx],
                    np.asarray(sv["event_lens"], dtype=np.int32)[pad_idx],
                    np.asarray(sv["desc_bk"])[pad_idx],
                    np.maximum(np.asarray(sv["legal_counts"], dtype=np.int32)[pad_idx], 1),
                    np.ascontiguousarray(ban_rii, dtype=np.bool_),
                )
                if has_sv_v73:
                    s2_raw_ib = s2_raw_ib + (
                        np.asarray(sv["tok_ext_u16"])[pad_idx],
                        np.asarray(sv["cand_feat_u16"])[pad_idx],
                    )

                def _run_idx_sv_ban() -> Any:
                    s2_dev_ib = jax.device_put(s2_raw_ib, self.sharding)
                    fut = self.stage2_actor_fn(params_obj, *s2_dev_ib)
                    _prefetch_d2h(fut)
                    return fut

                return _run_idx_sv_ban

            if flat_fn is not None and has_pack_pub:
                flat_u32 = self.sp.pack_slot_flat_pub_u32(slot_id, bucket)
                flat_np = np.array(flat_u32, copy=True) if copy_buf else np.asarray(flat_u32)
                return _make_flat_actor_runner(flat_fn, params_obj, bucket, flat_np, ban_rii)
            sv = self.sp.get_slot_views(slot_id)
            if flat_fn is not None and bucket == self.sp_batch_size and "flat_pub_u32" in sv:
                flat_np = (
                    np.array(sv["flat_pub_u32"], copy=True)
                    if copy_buf
                    else np.asarray(sv["flat_pub_u32"])
                )
                return _make_flat_actor_runner(flat_fn, params_obj, bucket, flat_np, ban_rii)
            has_sv_v73 = ("tok_ext_u16" in sv) and ("cand_feat_u16" in sv)
            if ban_rii is None:
                s2_raw_c: tuple[np.ndarray, ...] = (
                    np.asarray(sv["tok_pub_u16"][:bucket]),
                    np.asarray(sv["events_u32"][:bucket]),
                    np.asarray(sv["event_lens"][:bucket], dtype=np.int32),
                    np.asarray(sv["desc_bk"][:bucket]),
                    np.asarray(sv["legal_counts"][:bucket], dtype=np.int32),
                )
                if has_sv_v73:
                    s2_raw_c = s2_raw_c + (
                        np.asarray(sv["tok_ext_u16"][:bucket]),
                        np.asarray(sv["cand_feat_u16"][:bucket]),
                    )
                ban_d = self._get_zeros_ban_dev(bucket)

                def _run_c_sv_noban() -> Any:
                    s2_dev_c = jax.device_put(s2_raw_c, self.sharding)
                    fut = (
                        self.stage2_actor_fn(
                            params_obj, *s2_dev_c[:5], ban_d, s2_dev_c[5], s2_dev_c[6]
                        )
                        if has_sv_v73
                        else self.stage2_actor_fn(params_obj, *s2_dev_c, ban_d)
                    )
                    _prefetch_d2h(fut)
                    return fut

                return _run_c_sv_noban
            s2_raw_cb: tuple[np.ndarray, ...] = (
                np.asarray(sv["tok_pub_u16"][:bucket]),
                np.asarray(sv["events_u32"][:bucket]),
                np.asarray(sv["event_lens"][:bucket], dtype=np.int32),
                np.asarray(sv["desc_bk"][:bucket]),
                np.asarray(sv["legal_counts"][:bucket], dtype=np.int32),
                np.ascontiguousarray(ban_rii, dtype=np.bool_),
            )
            if has_sv_v73:
                s2_raw_cb = s2_raw_cb + (
                    np.asarray(sv["tok_ext_u16"][:bucket]),
                    np.asarray(sv["cand_feat_u16"][:bucket]),
                )

            def _run_c_sv_ban() -> Any:
                s2_dev_cb = jax.device_put(s2_raw_cb, self.sharding)
                fut = self.stage2_actor_fn(params_obj, *s2_dev_cb)
                _prefetch_d2h(fut)
                return fut

            return _run_c_sv_ban

        def _launch_single_style_actor(
            slot_id: int,
            bucket: int,
            params_obj: Any,
            lane_idx: np.ndarray | None = None,
            *,
            ban_rii: np.ndarray | None = None,
            copy_buf: bool = False,
        ) -> Any:
            runner = _prep_single_style_actor_call(
                slot_id,
                bucket,
                params_obj,
                lane_idx,
                ban_rii=ban_rii,
                copy_buf=copy_buf,
            )
            return _submit_or_run(runner)

        def _launch_multi_actor_jobs(
            slot_id: int,
            sub_specs: list[tuple[np.ndarray, int, Any, np.ndarray | None]],
        ) -> tuple[str, Any]:
            if not sub_specs:
                return ("multi", ([], []))
            # Guard same-slot indexed bucket cache reuse across multiple style sub-batches.
            future_buckets: list[set[int]] = [set() for _ in sub_specs]
            seen_after: set[int] = set()
            for idx_s in range(len(sub_specs) - 1, -1, -1):
                future_buckets[idx_s] = set(seen_after)
                seen_after.add(sub_specs[idx_s][1])
            overlap_each = (h2d_exec is not None) and (len(sub_specs) > 1 or _should_overlap_h2d())
            sub_ls: list[np.ndarray] = []
            handles: list[Any] = []
            for idx_s, (sub_l, b_s, p_obj, ban_ws) in enumerate(sub_specs):
                need_cp = (self._is_cpu_platform and len(sub_specs) > 1) or (
                    b_s in future_buckets[idx_s]
                )
                sub_ls.append(sub_l)
                runner = _prep_single_style_actor_call(
                    slot_id, b_s, p_obj, sub_l, ban_rii=ban_ws, copy_buf=need_cp
                )
                if overlap_each:
                    assert h2d_exec is not None
                    handles.append(h2d_exec.submit(runner))
                else:
                    handles.append(runner())
            return ("multi", (sub_ls, handles))

        use_all_seats_root_style = (
            (kw_style_map is None)
            and bool(getattr(self, "rollout_style_all_seats", False))
            and (len(self.style_actor_params) > 0)
        )

        def _get_steppable_mask(
            sv: dict[str, Any], n_lanes: int, filter_paused: bool
        ) -> np.ndarray:
            act_m = np.asarray(sv["active"][:n_lanes]) > 0
            if filter_paused and "max_ply" in sv and "ply_done" in sv:
                mp_a = np.asarray(sv["max_ply"][:n_lanes], dtype=np.int32)
                pd_a = np.asarray(sv["ply_done"][:n_lanes], dtype=np.int32)
                act_m = act_m & ((mp_a <= 0) | (pd_a < mp_a))
            return act_m

        def _launch_actor(
            slot_id: int,
            bucket: int,
            n_lanes: int,
            dama_lane: np.ndarray,
            *,
            ply: int = 0,
            n_active: int = -1,
            style_id: int = 0,
            filter_paused: bool = False,
            has_dama_hint: bool | None = None,
        ) -> Any:
            has_dama = bool(np.any(dama_lane)) if has_dama_hint is None else bool(has_dama_hint)
            if kw_style_map is None and (style_id == 0 or use_all_seats_root_style):
                single_p = (
                    self.actor_params if style_id == 0 else self.style_actor_params[style_id - 1]
                )
                # H6 + Fix #2: Compact active lanes for ply >= 3 when open lanes fit a smaller
                # bucket, and always filter out paused lanes (ply_done >= max_ply) when mixed
                # depths are active so normal roots are never redundantly fed to the actor.
                if filter_paused or (compact_active_lanes and ply >= 3):
                    if n_active == 0:
                        return ("empty", np.zeros((n_lanes,), dtype=np.int32))
                    b_cand = _pick_s2_bucket(n_active, self.s2_buckets) if n_active > 0 else bucket
                    if filter_paused or b_cand < bucket:
                        sv = self.sp.get_slot_views(slot_id)
                        act_m = _get_steppable_mask(sv, n_lanes, filter_paused)
                        active_idx = np.flatnonzero(act_m).astype(np.int32)
                        if active_idx.size == 0:
                            return ("empty", np.zeros((n_lanes,), dtype=np.int32))
                        b_new = _pick_s2_bucket(int(active_idx.size), self.s2_buckets)
                        if (filter_paused and int(active_idx.size) < n_lanes) or b_new < bucket:
                            ban_sub: np.ndarray | None = None
                            if has_dama:
                                r_seat = np.asarray(sv["root_seat"], dtype=np.int32)[active_idx]
                                a_seat = np.asarray(sv["actor_seat"], dtype=np.int32)[active_idx]
                                m_ban = dama_lane[active_idx] & (a_seat == r_seat)
                                if bool(np.any(m_ban)):
                                    ban_sub = np.zeros((b_new,), dtype=np.bool_)
                                    ban_sub[: int(active_idx.size)] = m_ban
                            return (
                                "indexed",
                                (
                                    active_idx,
                                    _launch_single_style_actor(
                                        slot_id,
                                        b_new,
                                        single_p,
                                        active_idx,
                                        ban_rii=ban_sub,
                                    ),
                                ),
                            )
                ban_full: np.ndarray | None = None
                if has_dama:
                    sv = self.sp.get_slot_views(slot_id)
                    r_seat = np.asarray(sv["root_seat"][:n_lanes], dtype=np.int32)
                    a_seat = np.asarray(sv["actor_seat"][:n_lanes], dtype=np.int32)
                    m_ban = dama_lane & (a_seat == r_seat)
                    if bool(np.any(m_ban)):
                        ban_full = np.zeros((bucket,), dtype=np.bool_)
                        ban_full[:n_lanes] = m_ban
                return (
                    "single",
                    _launch_single_style_actor(slot_id, bucket, single_p, ban_rii=ban_full),
                )
            if kw_style_map is None and style_id > 0:
                # PathB-P0-3 root-style mode (style_id > 0): Hero uses actor_params, Opponents use
                # single style_actor_params[style_id - 1] (at most 2 compact buckets + bundled D2H).
                opp_params = self.style_actor_params[style_id - 1]
                sv = self.sp.get_slot_views(slot_id)
                act_m = _get_steppable_mask(sv, n_lanes, filter_paused)
                act_lanes = np.flatnonzero(act_m).astype(np.int32)
                if act_lanes.size == 0:
                    return ("empty", np.zeros((n_lanes,), dtype=np.int32))
                r_seat = np.asarray(sv["root_seat"], dtype=np.int32)[act_lanes]
                a_seat = np.asarray(sv["actor_seat"], dtype=np.int32)[act_lanes]
                is_opp = a_seat != r_seat
                hero_l = act_lanes[~is_opp]
                opp_l = act_lanes[is_opp]
                if (
                    hero_l.size == 0
                    and opp_l.size == n_lanes
                    and (
                        not compact_active_lanes
                        or _pick_s2_bucket(int(opp_l.size), self.s2_buckets) == bucket
                    )
                ):
                    return (
                        "single",
                        _launch_single_style_actor(
                            slot_id,
                            bucket,
                            opp_params,
                            ban_rii=None,
                        ),
                    )
                sub_specs_r: list[tuple[np.ndarray, int, Any, np.ndarray | None]] = []
                if hero_l.size > 0:
                    b_h = _pick_s2_bucket(int(hero_l.size), self.s2_buckets)
                    ban_h: np.ndarray | None = None
                    if has_dama and bool(np.any(dama_lane[hero_l])):
                        ban_h = np.zeros((b_h,), dtype=np.bool_)
                        ban_h[: int(hero_l.size)] = dama_lane[hero_l]
                    sub_specs_r.append((hero_l, b_h, self.actor_params, ban_h))
                if opp_l.size > 0:
                    b_o = _pick_s2_bucket(int(opp_l.size), self.s2_buckets)
                    sub_specs_r.append((opp_l, b_o, opp_params, None))
                return _launch_multi_actor_jobs(slot_id, sub_specs_r)

            assert kw_style_map is not None
            sv = self.sp.get_slot_views(slot_id)
            act_m = _get_steppable_mask(sv, n_lanes, filter_paused)
            act_lanes = np.flatnonzero(act_m).astype(np.int32)
            if act_lanes.size == 0:
                return ("empty", np.zeros((n_lanes,), dtype=np.int32))
            r_seat = np.asarray(sv["root_seat"], dtype=np.int32)[act_lanes]
            a_seat = np.asarray(sv["actor_seat"], dtype=np.int32)[act_lanes]
            is_opp = a_seat != r_seat
            lane_style = np.where(is_opp, kw_style_map[act_lanes % k_worlds], 0)
            ban_act = (dama_lane[act_lanes] & (~is_opp)) if has_dama else None
            sub_specs_w: list[tuple[np.ndarray, int, Any, np.ndarray | None]] = []
            all_params = [self.actor_params, *self.style_actor_params]
            for s_id, p_obj in enumerate(all_params):
                sel_m = lane_style == s_id
                sub_l = act_lanes[sel_m]
                if sub_l.size == 0:
                    continue
                b_s = _pick_s2_bucket(int(sub_l.size), self.s2_buckets)
                ban_ws: np.ndarray | None = None
                if ban_act is not None and s_id == 0 and bool(np.any(ban_act[sel_m])):
                    ban_ws = np.zeros((b_s,), dtype=np.bool_)
                    ban_ws[: int(sub_l.size)] = ban_act[sel_m]
                sub_specs_w.append((sub_l, b_s, p_obj, ban_ws))
            return _launch_multi_actor_jobs(slot_id, sub_specs_w)

        def _collect_actor_acts(fut_obj: Any, n_lanes: int) -> np.ndarray:
            tag, payload = fut_obj
            if tag == "single":
                return np.asarray(jax.device_get(_resolve_fut(payload)), dtype=np.int32)[:n_lanes]
            if tag == "empty":
                return np.asarray(payload, dtype=np.int32)
            if tag == "indexed":
                active_idx, fut_i = payload
                acts = np.zeros((n_lanes,), dtype=np.int32)
                got = np.asarray(jax.device_get(_resolve_fut(fut_i)), dtype=np.int32)
                acts[active_idx] = got[: int(active_idx.size)]
                return acts
            acts = np.zeros((n_lanes,), dtype=np.int32)
            sub_ls, futs_obj = payload
            if sub_ls:
                if isinstance(futs_obj, list):
                    tpu_futs = [_resolve_fut(f_item) for f_item in futs_obj]
                else:
                    tpu_futs = _resolve_fut(futs_obj)
                got_list = jax.device_get(tpu_futs)
                for sub_l, got in zip(sub_ls, got_list):
                    acts[sub_l] = np.asarray(got, dtype=np.int32)[: int(sub_l.size)]
            return acts

        def _launch_vpub_cleanup_or_eval(slot_id: int, st: dict[str, Any]) -> bool:
            """Non-blocking Path C4 / SOL-Fix #4 cleanup ply or final V_pub leaf launch."""
            n_lanes = int(st["n_lanes"])
            cleanup_ply = int(st.get("cleanup_ply", 0))
            if (
                cleanup_ply < 3
                and self._step_wave_supports_skip_hero is not False
                and (count_nonhero_fn is None or int(count_nonhero_fn(slot_id)) > 0)
            ):
                sv_c = self.sp.get_slot_views(slot_id)
                act_c = np.asarray(sv_c["active"][:n_lanes]) > 0
                r_seat_c = np.asarray(sv_c["root_seat"][:n_lanes], dtype=np.int32)
                a_seat_c = np.asarray(sv_c["actor_seat"][:n_lanes], dtype=np.int32)
                nonhero_idx = np.flatnonzero(act_c & (a_seat_c != r_seat_c)).astype(np.int32)
                if nonhero_idx.size > 0:
                    if kw_style_map is not None:
                        lane_style_c = kw_style_map[nonhero_idx % k_worlds]
                        all_params_c = [self.actor_params, *self.style_actor_params]
                        sub_specs_c: list[tuple[np.ndarray, int, Any, np.ndarray | None]] = []
                        for s_id_c, p_obj_c in enumerate(all_params_c):
                            sub_c = nonhero_idx[lane_style_c == s_id_c]
                            if sub_c.size == 0:
                                continue
                            b_cs = _pick_s2_bucket(int(sub_c.size), self.s2_buckets)
                            sub_specs_c.append((sub_c, b_cs, p_obj_c, None))
                        st["phase"] = "cleanup"
                        st["cleanup_nonhero_idx"] = nonhero_idx
                        st["fut"] = _launch_multi_actor_jobs(slot_id, sub_specs_c)
                        return True
                    sub_opp_p = st.get("subwave_opp_params", self.actor_params)
                    b_c = _pick_s2_bucket(int(nonhero_idx.size), self.s2_buckets)
                    fut_c = _launch_single_style_actor(
                        slot_id,
                        b_c,
                        sub_opp_p,
                        nonhero_idx,
                        ban_rii=None,
                    )
                    st["phase"] = "cleanup"
                    st["cleanup_nonhero_idx"] = nonhero_idx
                    st["fut"] = ("indexed", (nonhero_idx, fut_c))
                    return True

            sv_f = self.sp.get_slot_views(slot_id)
            open_f = np.asarray(sv_f["active"][:n_lanes]) > 0
            open_idx = np.flatnonzero(open_f).astype(np.int32)
            if open_idx.size == 0:
                leaf_u = np.asarray(sv_f["leaf_util"][:n_lanes], dtype=np.float32).copy()
                lat_f = (np.asarray(sv_f["latched"][:n_lanes]) > 0).copy()
                _scatter_leaf(st, leaf_u, lat_f)
                return False

            b_vp = _pick_s2_bucket(int(open_idx.size), self.s2_buckets)
            vpub_flat_fn = self.stage2_vpub_flat_jits.get(b_vp)
            if vpub_flat_fn is not None and has_pack_pub_idx:
                flat_vp = np.asarray(
                    self.sp.pack_slot_flat_pub_indexed_u32(slot_id, open_idx, b_vp)
                )
                vp_spec = self._stage2_pub_split_specs.get(b_vp)
                if vp_spec is not None:
                    assert bf16_dtype is not None
                    vp_views = _slice_flat_pub_vpub_views(flat_vp, vp_spec, bf16_dtype)

                    def _run_vp_split() -> Any:
                        dev_vp = jax.device_put(vp_views, self.sharding)
                        fut = vpub_flat_fn(self.vpub_params, *dev_vp)
                        _prefetch_d2h(fut)
                        return fut

                    vpub_fut = _submit_or_run(_run_vp_split)
                else:

                    def _run_vp_flat() -> Any:
                        fut = vpub_flat_fn(self.vpub_params, jax.device_put(flat_vp, self.sharding))
                        _prefetch_d2h(fut)
                        return fut

                    vpub_fut = _submit_or_run(_run_vp_flat)
            elif self.stage2_vpub_fn is not None:
                n_o = int(open_idx.size)
                pad_idx = (
                    np.concatenate([open_idx, np.zeros((b_vp - n_o,), dtype=np.int32)])
                    if n_o < b_vp
                    else open_idx
                )
                vp_raw: tuple[np.ndarray, ...] = (
                    np.asarray(sv_f["tok_pub_u16"])[pad_idx],
                    np.asarray(sv_f["events_u32"])[pad_idx],
                    np.asarray(sv_f["event_lens"], dtype=np.int32)[pad_idx],
                )
                if "tok_ext_u16" in sv_f:
                    vp_raw = vp_raw + (np.asarray(sv_f["tok_ext_u16"])[pad_idx],)
                stage2_vpub_fn_loc = self.stage2_vpub_fn

                def _run_vp_sv() -> Any:
                    vp_dev = jax.device_put(vp_raw, self.sharding)
                    fut = stage2_vpub_fn_loc(self.vpub_params, *vp_dev)
                    _prefetch_d2h(fut)
                    return fut

                vpub_fut = _submit_or_run(_run_vp_sv)
            else:
                raise RuntimeError(
                    "open_leaf_mode='vpub_actor' requires stage2_vpub_flat_jits or stage2_vpub_fn"
                )
            # Defer host metadata copies until after async vpub H2D+TPU is already submitted.
            r_seat_vp = np.asarray(sv_f["root_seat"], dtype=np.int32)[open_idx]
            a_seat_vp = np.asarray(sv_f["actor_seat"], dtype=np.int32)[open_idx]
            rel_seat_vp = ((r_seat_vp - a_seat_vp) & 3).astype(np.int32)
            leaf_u = np.asarray(sv_f["leaf_util"][:n_lanes], dtype=np.float32).copy()
            lat_f = (np.asarray(sv_f["latched"][:n_lanes]) > 0).copy()
            st["phase"] = "vpub"
            st["fut"] = vpub_fut
            st["boot_open_idx"] = open_idx
            st["vpub_rel_seat"] = rel_seat_vp
            st["leaf_u"] = leaf_u
            st["open_f"] = open_f.copy()
            st["lat_f"] = lat_f
            return True

        def _finish_to_boot_or_write(slot_id: int, st: dict[str, Any]) -> bool:
            n_lanes = int(st["n_lanes"])
            sv_f = self.sp.get_slot_views(slot_id)
            open_f = np.asarray(sv_f["active"][:n_lanes]) > 0
            # 100% latched at depth D: skip leaf evaluation completely (0.00 ms).
            if not bool(np.any(open_f)):
                leaf_u = np.asarray(sv_f["leaf_util"][:n_lanes], dtype=np.float32).copy()
                lat_f = (np.asarray(sv_f["latched"][:n_lanes]) > 0).copy()
                _scatter_leaf(st, leaf_u, lat_f)
                return False
            if open_leaf_mode == "vgrp_only":
                leaf_u = np.asarray(sv_f["leaf_util"][:n_lanes], dtype=np.float32).copy()
                lat_f = (np.asarray(sv_f["latched"][:n_lanes]) > 0).copy()
                if vgrp_oracle is None:
                    raise RuntimeError(
                        "open_leaf_mode='vgrp_only' requires vgrp_oracle (--vgrp-ckpt); "
                        "refusing to silently return 0.0 on open leaves."
                    )
                eval_vgrp_fn = getattr(self.sp, "eval_open_leaves_vgrp", None)
                eval_slot_vgrp_fn = getattr(self.sp, "eval_slot_vgrp_u32", None)
                if eval_vgrp_fn is not None:
                    eval_vgrp_fn(slot_id, payoff=self.payoff)
                    leaf_u = np.asarray(
                        self.sp.get_slot_views(slot_id)["leaf_util"][:n_lanes], dtype=np.float32
                    ).copy()
                elif eval_slot_vgrp_fn is not None:
                    v_out = eval_slot_vgrp_fn(slot_id, payoff=self.payoff)
                    leaf_u = np.where(open_f, np.asarray(v_out, dtype=np.float32)[:n_lanes], leaf_u)
                elif hasattr(vgrp_oracle, "eval_state_bytes") and hasattr(
                    self.sp, "get_state_bytes"
                ):
                    r_seats = np.asarray(sv_f["root_seat"][:n_lanes], dtype=np.int32)
                    for lane_i in np.flatnonzero(open_f).tolist():
                        sb_l = self.sp.get_state_bytes(slot_id, lane_i)
                        ev_l = vgrp_oracle.eval_state_bytes(sb_l, payoff=self.payoff)
                        leaf_u[lane_i] = float(ev_l["util"][int(r_seats[lane_i]) & 3])
                else:
                    raise RuntimeError(
                        "open_leaf_mode='vgrp_only' requires BeliefSearchPool.eval_open_leaves_vgrp "
                        "or vgrp_oracle.eval_state_bytes + get_state_bytes."
                    )
                _scatter_leaf(st, leaf_u, lat_f)
                return False

            if open_leaf_mode == "vpub_actor":
                st["cleanup_ply"] = 0
                return _launch_vpub_cleanup_or_eval(slot_id, st)

            if self.stage2_boot_fn is None and not self.stage2_boot_flat_jits:
                raise RuntimeError(
                    f"open_leaf_mode={open_leaf_mode!r} requires PrivQ boot evaluator"
                )
            self.sp.encode_open_leaves_priv(slot_id)
            orig_bucket = int(st["bucket"])
            open_idx = np.flatnonzero(open_f).astype(np.int32)
            b_boot = (
                _pick_s2_bucket(int(open_idx.size), self.s2_buckets)
                if compact_active_lanes
                else orig_bucket
            )
            use_compacted_boot = compact_active_lanes and (b_boot < orig_bucket)

            def _make_flat_boot_runner(
                boot_flat_fn_loc: Callable[..., Any], b_loc: int, flat_b_np: np.ndarray
            ) -> Callable[[], Any]:
                b_spec = self._stage2_boot_split_specs.get(b_loc)
                if b_spec is not None:
                    assert bf16_dtype is not None
                    b_views = _slice_flat_boot_views(flat_b_np, b_spec, bf16_dtype)

                    def _run_boot_split() -> Any:
                        dev_b = jax.device_put(b_views, self.sharding)
                        fut = boot_flat_fn_loc(self.privq_boot_params, *dev_b)
                        _prefetch_d2h(fut)
                        return fut

                    return _run_boot_split

                def _run_boot_flat() -> Any:
                    fut = boot_flat_fn_loc(
                        self.privq_boot_params, jax.device_put(flat_b_np, self.sharding)
                    )
                    _prefetch_d2h(fut)
                    return fut

                return _run_boot_flat

            boot_open_idx: np.ndarray | None = None
            boot_fut: Any = None
            if use_compacted_boot:
                boot_flat_fn = self.stage2_boot_flat_jits.get(b_boot)
                if boot_flat_fn is not None and has_pack_boot_idx:
                    flat_b = np.asarray(
                        self.sp.pack_slot_flat_boot_indexed_u32(slot_id, open_idx, b_boot)
                    )
                    boot_fut = _submit_or_run(_make_flat_boot_runner(boot_flat_fn, b_boot, flat_b))
                    boot_open_idx = open_idx
                elif boot_flat_fn is None:
                    assert self.stage2_boot_fn is not None
                    sv_f = self.sp.get_slot_views(slot_id)
                    n_o = int(open_idx.size)
                    pad_idx = (
                        np.concatenate([open_idx, np.zeros((b_boot - n_o,), dtype=np.int32)])
                        if n_o < b_boot
                        else open_idx
                    )
                    rel_hero = (
                        np.asarray(sv_f["root_seat"], dtype=np.int32)[pad_idx]
                        - np.asarray(sv_f["actor_seat"], dtype=np.int32)[pad_idx]
                    ) & 3
                    boot_raw_c: tuple[np.ndarray, ...] = (
                        np.asarray(sv_f["tok_pub_u16"])[pad_idx],
                        np.asarray(sv_f["priv_extra_u16"])[pad_idx],
                        np.asarray(sv_f["events_u32"])[pad_idx],
                        np.asarray(sv_f["event_lens"], dtype=np.int32)[pad_idx],
                        rel_hero,
                    )
                    if "tok_ext_u16" in sv_f:
                        boot_raw_c = boot_raw_c + (np.asarray(sv_f["tok_ext_u16"])[pad_idx],)
                    stage2_boot_fn_c = self.stage2_boot_fn

                    def _run_boot_sv_c() -> Any:
                        boot_dev_c = jax.device_put(boot_raw_c, self.sharding)
                        fut = stage2_boot_fn_c(self.privq_boot_params, *boot_dev_c)
                        _prefetch_d2h(fut)
                        return fut

                    boot_fut = _submit_or_run(_run_boot_sv_c)
                    boot_open_idx = open_idx
                else:
                    use_compacted_boot = False
            if not use_compacted_boot:
                boot_flat_fn = self.stage2_boot_flat_jits.get(orig_bucket)
                if boot_flat_fn is not None and has_pack_boot:
                    flat_b = np.asarray(self.sp.pack_slot_flat_boot_u32(slot_id, orig_bucket))
                    boot_fut = _submit_or_run(
                        _make_flat_boot_runner(boot_flat_fn, orig_bucket, flat_b)
                    )
                else:
                    assert self.stage2_boot_fn is not None
                    sv_f = self.sp.get_slot_views(slot_id)
                    rel_hero = (
                        np.asarray(sv_f["root_seat"][:orig_bucket], dtype=np.int32)
                        - np.asarray(sv_f["actor_seat"][:orig_bucket], dtype=np.int32)
                    ) & 3
                    boot_raw_f: tuple[np.ndarray, ...] = (
                        np.asarray(sv_f["tok_pub_u16"][:orig_bucket]),
                        np.asarray(sv_f["priv_extra_u16"][:orig_bucket]),
                        np.asarray(sv_f["events_u32"][:orig_bucket]),
                        np.asarray(sv_f["event_lens"][:orig_bucket], dtype=np.int32),
                        rel_hero,
                    )
                    if "tok_ext_u16" in sv_f:
                        boot_raw_f = boot_raw_f + (np.asarray(sv_f["tok_ext_u16"][:orig_bucket]),)
                    stage2_boot_fn_f = self.stage2_boot_fn

                    def _run_boot_sv_f() -> Any:
                        boot_dev_f = jax.device_put(boot_raw_f, self.sharding)
                        fut = stage2_boot_fn_f(self.privq_boot_params, *boot_dev_f)
                        _prefetch_d2h(fut)
                        return fut

                    boot_fut = _submit_or_run(_run_boot_sv_f)
            # Defer host metadata copies until after async boot H2D+TPU is already submitted.
            leaf_u = np.asarray(sv_f["leaf_util"][:n_lanes], dtype=np.float32).copy()
            lat_f = (np.asarray(sv_f["latched"][:n_lanes]) > 0).copy()
            st["phase"] = "boot"
            st["fut"] = boot_fut
            st["boot_open_idx"] = boot_open_idx
            st["leaf_u"] = leaf_u
            st["open_f"] = open_f.copy()
            st["lat_f"] = lat_f
            return True

        def _kick_prefetch_next_wave() -> None:
            nonlocal prefetched_wave, ragged_wave_seq
            if prep_exec is None or prefetched_wave is not None:
                return
            if pending_ragged:
                pg_n, pcs_n, pmp_n, bucket_n, style_id_n = pending_ragged.popleft()
                ragged_wave_seq += 1
                seq_n = ragged_wave_seq
                prefetched_wave = (
                    "ragged",
                    prep_exec.submit(
                        _prep_ragged_wave_host,
                        pg_n,
                        pcs_n,
                        pmp_n,
                        bucket_n,
                        style_id_n,
                        seq_n,
                        last_worlds=self._last_worlds,
                        slots=slots,
                        dama_slot_mask=dama_slot_mask,
                        k_worlds=k_worlds,
                        base_s=base_s,
                    ),
                )
            elif pending_rect:
                sub_idx_n, bucket_n, m_loc_n, style_id_n = pending_rect.popleft()
                prefetched_wave = (
                    "rect",
                    prep_exec.submit(
                        _prep_rect_wave_host,
                        sub_idx_n,
                        bucket_n,
                        m_loc_n,
                        style_id_n,
                        last_worlds=self._last_worlds,
                        slots=slots,
                        sl_m=sl_m,
                        dama_slot_mask=dama_slot_mask,
                        k_worlds=k_worlds,
                        base_s=base_s,
                    ),
                )

        def _start_ragged_subwave(
            slot_id: int, pkt: _StagedRaggedWaveHost
        ) -> dict[str, Any] | None:
            n_active = int(
                self.sp.load_stage2_wave_ragged(
                    slot_id,
                    pkt.sb_list,
                    pkt.w_sub,
                    pkt.pair_root_idx,
                    pkt.pair_cand_actions,
                    world_valid=pkt.wv_sub,
                    pair_max_ply=(
                        np.ascontiguousarray(pkt.pair_max_ply, dtype=np.int32)
                        if pkt.min_mp > 0
                        else None
                    ),
                    wave_seed=pkt.wave_seed,
                    payoff=self.payoff,
                    active_bucket=pkt.bucket,
                )
            )
            n_lanes = int(pkt.pair_g_global.size) * k_worlds
            sub_opp_p = (
                self.actor_params
                if pkt.style_id == 0
                else self.style_actor_params[pkt.style_id - 1]
            )
            st: dict[str, Any] = {
                "is_ragged": True,
                "pair_g_global": pkt.pair_g_global,
                "pair_cand_slots": pkt.pair_cand_slots,
                "bucket": pkt.bucket,
                "style_id": pkt.style_id,
                "subwave_opp_params": sub_opp_p,
                "dama_lane": pkt.dama_lane,
                "has_dama": pkt.has_dama,
                "n_lanes": n_lanes,
                "n_active": n_active,
                "min_depth": pkt.min_mp,
                "depth_eff": pkt.depth_eff,
                "has_mixed_depth": pkt.has_mixed_depth,
                "ply": 0,
                "cleanup_ply": 0,
                "cleanup_nonhero_idx": None,
                "phase": "actor",
                "fut": None,
                "boot_open_idx": None,
                "vpub_rel_seat": None,
                "leaf_u": None,
                "open_f": None,
                "lat_f": None,
            }
            if n_active == 0 or pkt.depth_eff <= 0:
                if _finish_to_boot_or_write(slot_id, st):
                    return st
                return None
            st["fut"] = _launch_actor(
                slot_id,
                pkt.bucket,
                n_lanes,
                pkt.dama_lane,
                ply=0,
                n_active=n_active,
                style_id=pkt.style_id,
                filter_paused=False,
                has_dama_hint=pkt.has_dama,
            )
            return st

        def _start_subwave(slot_id: int, pkt: _StagedRectWaveHost) -> dict[str, Any] | None:
            load_kw: dict[str, Any] = {
                "world_valid": pkt.wv_sub,
                "wave_seed": pkt.wave_seed,
                "payoff": self.payoff,
            }
            if self._load_wave_supports_active_bucket is not False:
                try:
                    n_active = int(
                        self.sp.load_stage2_wave(
                            slot_id,
                            pkt.sb_list,
                            pkt.w_sub,
                            pkt.cands,
                            active_bucket=pkt.bucket,
                            **load_kw,
                        )
                    )
                    self._load_wave_supports_active_bucket = True
                except TypeError:
                    self._load_wave_supports_active_bucket = False
                    n_active = int(
                        self.sp.load_stage2_wave(
                            slot_id, pkt.sb_list, pkt.w_sub, pkt.cands, **load_kw
                        )
                    )
            else:
                n_active = int(
                    self.sp.load_stage2_wave(slot_id, pkt.sb_list, pkt.w_sub, pkt.cands, **load_kw)
                )
            n_lanes = int(pkt.sub_idx.size) * pkt.m_loc * k_worlds
            has_deep = (
                deep_mask is not None
                and int(deep_mask.shape[0]) == g_cnt
                and oo_depth > 0
                and bool(np.any(deep_mask[pkt.sub_idx]))
            )
            depth_eff = oo_depth if has_deep else int(rollout_depth)
            sub_opp_p = (
                self.actor_params
                if pkt.style_id == 0
                else self.style_actor_params[pkt.style_id - 1]
            )
            st: dict[str, Any] = {
                "is_ragged": False,
                "sub_idx": pkt.sub_idx,
                "bucket": pkt.bucket,
                "m_sh": pkt.m_loc,
                "style_id": pkt.style_id,
                "subwave_opp_params": sub_opp_p,
                "cands": pkt.cands,
                "cand_slots": pkt.cand_slots,
                "dama_lane": pkt.dama_lane,
                "has_dama": pkt.has_dama,
                "n_lanes": n_lanes,
                "n_active": n_active,
                "min_depth": depth_eff,
                "depth_eff": depth_eff,
                "has_mixed_depth": False,
                "ply": 0,
                "cleanup_ply": 0,
                "cleanup_nonhero_idx": None,
                "phase": "actor",
                "fut": None,
                "boot_open_idx": None,
                "vpub_rel_seat": None,
                "leaf_u": None,
                "open_f": None,
                "lat_f": None,
            }
            if n_active == 0 or depth_eff <= 0:
                if _finish_to_boot_or_write(slot_id, st):
                    return st
                return None
            st["fut"] = _launch_actor(
                slot_id,
                pkt.bucket,
                n_lanes,
                pkt.dama_lane,
                ply=0,
                n_active=n_active,
                style_id=pkt.style_id,
                has_dama_hint=pkt.has_dama,
            )
            return st

        def _refill_slots() -> None:
            nonlocal prefetched_wave, ragged_wave_seq
            while len(in_flight) < 2 and _has_pending_waves():
                free_s = 0 if active_slots[0] is None else 1
                assert active_slots[free_s] is None
                if prefetched_wave is not None:
                    w_kind, w_fut = prefetched_wave
                    prefetched_wave = None
                    pkt_ready = w_fut.result()
                    _kick_prefetch_next_wave()
                    st_n = (
                        _start_ragged_subwave(free_s, pkt_ready)
                        if w_kind == "ragged"
                        else _start_subwave(free_s, pkt_ready)
                    )
                elif pending_ragged:
                    pg_n, pcs_n, pmp_n, bucket_n, style_id_n = pending_ragged.popleft()
                    ragged_wave_seq += 1
                    pkt_r = _prep_ragged_wave_host(
                        pg_n,
                        pcs_n,
                        pmp_n,
                        bucket_n,
                        style_id_n,
                        ragged_wave_seq,
                        last_worlds=self._last_worlds,
                        slots=slots,
                        dama_slot_mask=dama_slot_mask,
                        k_worlds=k_worlds,
                        base_s=base_s,
                    )
                    _kick_prefetch_next_wave()
                    st_n = _start_ragged_subwave(free_s, pkt_r)
                else:
                    sub_idx_n, bucket_n, m_loc_n, style_id_n = pending_rect.popleft()
                    pkt_q = _prep_rect_wave_host(
                        sub_idx_n,
                        bucket_n,
                        m_loc_n,
                        style_id_n,
                        last_worlds=self._last_worlds,
                        slots=slots,
                        sl_m=sl_m,
                        dama_slot_mask=dama_slot_mask,
                        k_worlds=k_worlds,
                        base_s=base_s,
                    )
                    _kick_prefetch_next_wave()
                    st_n = _start_subwave(free_s, pkt_q)
                if st_n is not None:
                    active_slots[free_s] = st_n
                    in_flight.append(free_s)
            _kick_prefetch_next_wave()

        def _drain_pending_h2d_futs() -> None:
            nonlocal prefetched_wave
            if prefetched_wave is not None:
                _, p_fut = prefetched_wave
                prefetched_wave = None
                wait_futures((p_fut,))
            for st_rem in active_slots:
                if st_rem is None:
                    continue
                f_obj = st_rem.get("fut")
                if isinstance(f_obj, Future):
                    wait_futures((f_obj,))
                elif isinstance(f_obj, tuple) and len(f_obj) == 2:
                    tag_r, pay_r = f_obj
                    if tag_r == "single" and isinstance(pay_r, Future):
                        wait_futures((pay_r,))
                    elif (
                        tag_r in ("indexed", "multi")
                        and isinstance(pay_r, tuple)
                        and len(pay_r) == 2
                    ):
                        sub_f = pay_r[1]
                        if isinstance(sub_f, Future):
                            wait_futures((sub_f,))
                        elif isinstance(sub_f, list):
                            live_f = tuple(x for x in sub_f if isinstance(x, Future))
                            if live_f:
                                wait_futures(live_f)

        try:
            _refill_slots()
            while in_flight:
                slot_id = in_flight.popleft()
                st = active_slots[slot_id]
                assert st is not None
                if st["phase"] == "actor":
                    n_lanes = int(st["n_lanes"])
                    acts_full = _collect_actor_acts(st["fut"], n_lanes)
                    st["fut"] = None
                    n_active = int(
                        self.sp.step_wave(
                            slot_id,
                            acts_full,
                            actions_are_cand_idx=True,
                            payoff=self.payoff,
                        )
                    )
                    st["n_active"] = n_active
                    next_ply = int(st["ply"]) + 1
                    st["ply"] = next_ply
                    has_mixed = bool(st.get("has_mixed_depth", False))
                    filter_paused = has_mixed and (next_ply >= int(st.get("min_depth", 0)))
                    if filter_paused:
                        if count_steppable_fn is not None:
                            n_steppable = int(count_steppable_fn(slot_id))
                        else:
                            sv_s = self.sp.get_slot_views(slot_id)
                            n_steppable = int(np.sum(_get_steppable_mask(sv_s, n_lanes, True)))
                    else:
                        n_steppable = n_active
                    if next_ply < int(st["depth_eff"]) and n_steppable > 0:
                        st["fut"] = _launch_actor(
                            slot_id,
                            int(st["bucket"]),
                            n_lanes,
                            st["dama_lane"],
                            ply=next_ply,
                            n_active=n_steppable,
                            style_id=int(st["style_id"]),
                            filter_paused=filter_paused,
                            has_dama_hint=bool(st.get("has_dama", False)),
                        )
                        in_flight.append(slot_id)
                    elif _finish_to_boot_or_write(slot_id, st):
                        in_flight.append(slot_id)
                    else:
                        active_slots[slot_id] = None
                        _refill_slots()
                elif st["phase"] == "cleanup":
                    n_lanes = int(st["n_lanes"])
                    acts_c = _collect_actor_acts(st["fut"], n_lanes)
                    st["fut"] = None
                    st["cleanup_nonhero_idx"] = None
                    if self._step_wave_supports_skip_hero is not False:
                        try:
                            self.sp.step_wave(
                                slot_id,
                                acts_c,
                                actions_are_cand_idx=True,
                                payoff=self.payoff,
                                skip_hero_turn=True,
                            )
                            self._step_wave_supports_skip_hero = True
                        except TypeError:
                            self._step_wave_supports_skip_hero = False
                    st["cleanup_ply"] = int(st.get("cleanup_ply", 0)) + 1
                    if _launch_vpub_cleanup_or_eval(slot_id, st):
                        in_flight.append(slot_id)
                    else:
                        active_slots[slot_id] = None
                        _refill_slots()
                elif st["phase"] == "vpub":
                    u4_seats = np.asarray(jax.device_get(_resolve_fut(st["fut"])), dtype=np.float32)
                    st["fut"] = None
                    # Refill slot & kick next wave H2D+TPU BEFORE host leaf scatter.
                    active_slots[slot_id] = None
                    _refill_slots()
                    open_idx = st["boot_open_idx"]
                    rel_seat_vp = st["vpub_rel_seat"]
                    leaf_u = st["leaf_u"]
                    n_o = int(open_idx.size)
                    leaf_u[open_idx] = u4_seats[np.arange(n_o, dtype=np.int32), rel_seat_vp]
                    _scatter_leaf(st, leaf_u, st["lat_f"])
                else:
                    boot_full = np.asarray(
                        jax.device_get(_resolve_fut(st["fut"])), dtype=np.float32
                    )
                    st["fut"] = None
                    # Refill slot & kick next wave H2D+TPU BEFORE host leaf scatter.
                    active_slots[slot_id] = None
                    _refill_slots()
                    boot_open_idx = st.get("boot_open_idx")
                    if boot_open_idx is not None:
                        leaf_u = st["leaf_u"]
                        leaf_u[boot_open_idx] = boot_full[: int(boot_open_idx.size)]
                    else:
                        leaf_u = np.where(
                            st["open_f"], boot_full[: int(st["n_lanes"])], st["leaf_u"]
                        )
                    _scatter_leaf(st, leaf_u, st["lat_f"])
        finally:
            _drain_pending_h2d_futs()
        return {"u_leaf": u_leaf, "leaf_latched": leaf_latched}


def evaluate_search_tpu(
    cfg: SearchEvalConfig,
    *,
    eval_pool: Any | None = None,
    search_pool: BeliefSearchPool | None = None,
) -> dict[str, Any]:
    """Run canonical TPU search evaluation and emit ClearML-compatible JSON with P1-25 fields."""
    cfg.validate()
    import jax
    import jax.numpy as jnp
    from hydra3_tpu.config import (
        CAND_FEAT_COLS_V73,
        PRIV_EXTRA_COLS,
        PUBLIC_WIRE_WIDTH,
        SEQ_LEN,
        TOK_EXT_COLS_V73,
        V72ModelConfig,
        detect_tpu_kernel_config,
        infer_model_cfg_from_ckpt,
        payoff_vector,
    )
    from hydra3_tpu.eval_tpu import (
        _EVENT_GRU_KEYS,
        _call_slices_fn,
        _flat_slice_span,
        eval_infer_params_to_dict,
        pack_eval_infer_params,
    )
    from hydra3_tpu.ext.eval_ext_tpu import (
        ExtEvalConfig,
        atomic_write_json,
        create_ext_eval_pool,
        evaluate_ext_tpu,
    )
    from hydra3_tpu.kernels.dispatch import make_kernel_ops
    from hydra3_tpu.model import (
        _apply_cand_direct_post_vmem,
        _fn_accepts_kwarg,
        backbone_forward,
        edit_scorer_forward,
        event_gru_forward,
        forward_model,
    )
    from hydra3_tpu.safetensors_io import load_safetensors_metadata, load_safetensors_params
    from hydra3_tpu.search_opd_tpu import make_stage1_privq_broadcast_fn
    from hydra3_tpu.trainer import boot_val_infer_params_to_dict, pack_boot_val_infer_params
    from jax import lax
    from safetensors import safe_open as st_safe_open

    wire_v = int(cfg.wire_version)
    opp_wire_v = int(cfg.opp_wire_version)
    is_v73 = wire_v >= 7
    max_ev = 96 if is_v73 else 72

    def _resolve_ckpt_cfg(
        ckpt_path: str | Path,
        requested: str,
        *,
        is_priv_qcritic: bool = False,
        req_wire_v: int | None = None,
    ) -> V72ModelConfig:
        req = str(requested or "auto").strip().lower() or "auto"
        if req == "tiny":
            wv = wire_v if req_wire_v is None else int(req_wire_v)
            return V72ModelConfig.from_preset(
                "tiny", is_priv_qcritic=is_priv_qcritic, wire_version=wv
            )
        with st_safe_open(str(ckpt_path), framework="numpy") as f:
            ckpt_keys = list(f.keys())
            ckpt_shapes = {k: tuple(int(d) for d in f.get_slice(k).get_shape()) for k in ckpt_keys}
            ckpt_meta = dict(f.metadata() or {})
        return infer_model_cfg_from_ckpt(
            ckpt_keys,
            ckpt_shapes,
            preset=req,
            is_priv_qcritic=is_priv_qcritic,
            wire_version=req_wire_v,
            metadata=ckpt_meta,
        )

    def _apply_rec_loops(cfg_base: V72ModelConfig, k_req: int) -> V72ModelConfig:
        k_i = int(k_req)
        if k_i <= 0 or cfg_base.rec_core_len <= 0 or k_i == cfg_base.rec_loops:
            return cfg_base
        with_fn = getattr(cfg_base, "with_rec_loops", None)
        if callable(with_fn):
            return with_fn(k_i)
        return replace(cfg_base, rec_loops=k_i)

    hero_meta: dict[str, str] = (
        dict(load_safetensors_metadata(cfg.cand_ckpt))
        if cfg.cand_ckpt and Path(cfg.cand_ckpt).is_file()
        else {}
    )
    hero_ckpt_cfg = _resolve_ckpt_cfg(
        cfg.cand_ckpt, cfg.cand_arch, is_priv_qcritic=False, req_wire_v=wire_v
    )
    hero_cfg = _apply_rec_loops(hero_ckpt_cfg, cfg.cand_rec_loops)
    cand_is_tiny = str(cfg.cand_arch).strip().lower() == "tiny"
    if str(cfg.cand_arch).strip().lower() in ("", "auto"):
        cfg = replace(cfg, cand_arch=hero_cfg.preset)
    if cfg.ext_opp_type() == "v72" and cfg.opp_ckpt and Path(cfg.opp_ckpt).is_file():
        opp_v72_cfg = _resolve_ckpt_cfg(
            cfg.opp_ckpt, cfg.opp_arch, is_priv_qcritic=False, req_wire_v=opp_wire_v
        )
        if str(cfg.opp_arch).strip().lower() in ("", "auto"):
            cfg = replace(cfg, opp_arch=opp_v72_cfg.preset)

    ext_kw = {
        f.name: getattr(cfg, f.name)
        for f in fields(ExtEvalConfig)
        if hasattr(cfg, f.name)
        and f.name
        not in (
            "opp_type",
            "json_out",
            "profile_xprof_dir",
            "cand_wire_version",
            "opp_wire_version",
        )
    }
    ext_cfg = ExtEvalConfig(
        opp_type=cfg.ext_opp_type(),
        json_out="",
        cand_wire_version=wire_v,
        opp_wire_version=opp_wire_v,
        **ext_kw,
    )
    dev = jax.devices()[0]
    sh = jax.sharding.SingleDeviceSharding(dev)
    is_cpu = dev.platform == "cpu"
    kcfg = detect_tpu_kernel_config("xla" if is_cpu else cfg.kernel_backend)  # type: ignore[arg-type]
    eff_backend = "xla" if is_cpu else kcfg.backend
    _, rkops = make_kernel_ops(eff_backend, directed_graph_bias=hero_cfg.directed_graph_bias)
    rkops_by_dir: dict[bool, dict[str, Any]] = {hero_cfg.directed_graph_bias: rkops}

    def _get_rkops(dir_gb: bool) -> dict[str, Any]:
        flag = bool(dir_gb)
        if flag not in rkops_by_dir:
            _, ops_d = make_kernel_ops(eff_backend, directed_graph_bias=flag)
            rkops_by_dir[flag] = ops_d
        return rkops_by_dir[flag]

    if cfg.search_mode == "0ply":
        print(
            f"[eval-search-tpu] 0ply mode: apply_cert_bottom_0ply={bool(cfg.apply_cert_bottom_0ply)} "
            f"wire_version={wire_v}",
            flush=True,
        )
        if not cfg.apply_cert_bottom_0ply:
            summary = attach_search_telemetry(
                evaluate_ext_tpu(ext_cfg, pool=eval_pool, device=dev),
                cfg,
                SearchTelemetryAccumulator(),
                cand_rec_loops=int(hero_cfg.rec_loops),
                s2_rollout_rec_loops=int(hero_cfg.rec_loops),
            )
            if cfg.json_out:
                atomic_write_json(cfg.json_out, summary)
            return summary
        hero_p_0 = jax.device_put(
            load_safetensors_params(cfg.cand_ckpt, hero_ckpt_cfg, strict=True), sh
        )
        hero_packer_0 = _make_rollout_packer(hero_cfg, rkops)
        hero_sw_0 = (
            jax.device_put(hero_packer_0(hero_p_0), sh) if hero_packer_0 is not None else None
        )
        hero_inf_0 = jax.jit(lambda p, sw: pack_eval_infer_params(p, hero_cfg, sw))(
            hero_p_0, hero_sw_0
        )

        @jax.jit
        def _hero_0ply_jit(
            h_inf: Any,
            tok_u16: jax.Array,
            ev: jax.Array,
            el: jax.Array,
            db: jax.Array,
            lc: jax.Array,
            tok_ext_u16: jax.Array | None = None,
            cand_feat_u16: jax.Array | None = None,
        ) -> dict[str, jax.Array]:
            out = forward_model(
                eval_infer_params_to_dict(h_inf),
                hero_cfg,
                lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
                tokens_ext_bf16=(
                    lax.bitcast_convert_type(tok_ext_u16, jnp.bfloat16)
                    if tok_ext_u16 is not None
                    else None
                ),
                events_u32=ev,
                event_lens=el,
                desc_bk=db,
                cand_feat_bf16=(
                    lax.bitcast_convert_type(cand_feat_u16, jnp.bfloat16)
                    if cand_feat_u16 is not None
                    else None
                ),
                legal_counts=lc,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
            )
            assert out.action_logits is not None
            return {"action_logits": out.action_logits.astype(jnp.float32)}

        def _actor_0ply_wrapper(
            tok: np.ndarray,
            ev: np.ndarray,
            el: np.ndarray,
            db: np.ndarray,
            lc: np.ndarray,
            tok_ext: np.ndarray | None = None,
            cand_feat: np.ndarray | None = None,
        ) -> dict[str, Any]:
            if tok_ext is not None and cand_feat is not None:
                args_d = jax.device_put((tok, ev, el, db, lc, tok_ext, cand_feat), sh)
                return _hero_0ply_jit(hero_inf_0, *args_d)
            tok_d, ev_d, el_d, db_d, lc_d = jax.device_put((tok, ev, el, db, lc), sh)
            return _hero_0ply_jit(hero_inf_0, tok_d, ev_d, el_d, db_d, lc_d)

        if not is_cpu:
            for bi in ext_cfg.resolve_buckets(cfg.cohort_batch):
                w_raw: tuple[np.ndarray, ...] = (
                    np.zeros((bi, 39, 128), dtype=np.uint16),
                    np.zeros((bi, max_ev), dtype=np.uint32),
                    np.zeros((bi,), dtype=np.int32),
                    np.full((bi, 32, 16), -1, dtype=np.int8),
                    np.ones((bi,), dtype=np.int32),
                )
                if is_v73:
                    w_raw = w_raw + (
                        np.zeros((bi, 39, TOK_EXT_COLS_V73), dtype=np.uint16),
                        np.zeros((bi, 32, CAND_FEAT_COLS_V73), dtype=np.uint16),
                    )
                w_args = jax.device_put(w_raw, sh)
                jax.block_until_ready(_hero_0ply_jit(hero_inf_0, *w_args))

        coord_0 = DesignCSearchCoordinator(cfg, actor_forward_fn=_actor_0ply_wrapper, sharding=sh)
        replay_on = bool(str(cfg.dump_replays_out).strip()) and int(cfg.dump_replays_games) > 0
        coord_0.record_debug_meta = replay_on

        def _hero_0ply_selector(_cohort_idx: int, prep: dict[str, Any]) -> np.ndarray:
            n_hero = int(prep.get("n_hero", 0))
            lc_hero = np.array(prep["hero_legal_counts"], dtype=np.int32, copy=True)
            if n_hero < lc_hero.shape[0]:
                lc_hero[n_hero:] = 0
            chosen = coord_0.select_actions(
                np.asarray(prep["hero_tok_pad128_u16"]),
                np.asarray(prep["hero_events_u32"]),
                np.asarray(prep["hero_event_lens"], dtype=np.int32),
                np.asarray(prep["hero_desc_bk"]),
                lc_hero,
                game_indices=np.arange(int(lc_hero.shape[0]), dtype=np.int32),
                tok_ext_u16=(
                    np.asarray(prep["hero_tok_ext_u16"]) if "hero_tok_ext_u16" in prep else None
                ),
                cand_feat_u16=(
                    np.asarray(prep["hero_cand_feat_u16"]) if "hero_cand_feat_u16" in prep else None
                ),
            )
            return np.asarray(chosen[:n_hero], dtype=np.int32)

        summary = attach_search_telemetry(
            evaluate_ext_tpu(
                ext_cfg,
                pool=eval_pool,
                device=dev,
                hero_params_override=hero_p_0,
                hero_cfg_override=hero_ckpt_cfg,
                hero_action_selector=_hero_0ply_selector,
                replay_search_meta_fn=coord_0.pop_last_batch_debug if replay_on else None,
            ),
            cfg,
            coord_0.telemetry,
            cand_rec_loops=int(hero_cfg.rec_loops),
            s2_rollout_rec_loops=int(hero_cfg.rec_loops),
        )
        if cfg.json_out:
            atomic_write_json(cfg.json_out, summary)
        return summary

    skip_s1_eval = bool(cfg.skip_stage1_privq) and (cfg.search_mode == "design_c_2stage")
    need_privq_boot = cfg.open_leaf_mode in ("privq", "privq_boot")
    need_privq_model = (not skip_s1_eval) or need_privq_boot
    if need_privq_model:
        privq_req_arch = (
            "tiny"
            if (cand_is_tiny and str(cfg.privq_arch).strip().lower() in ("", "auto"))
            else cfg.resolved_privq_arch()
        )
        privq_cfg = _resolve_ckpt_cfg(
            cfg.privq_ckpt, privq_req_arch, is_priv_qcritic=True, req_wire_v=wire_v
        )
    else:
        privq_cfg = replace(hero_cfg, is_priv_qcritic=True, enable_cand_direct=False)
    privq_rkops = _get_rkops(privq_cfg.directed_graph_bias)
    # P0-08: keep full hero_p_raw (including belief.* params!) for Actor B1/B2 & B-Net encoding.
    hero_p_raw = jax.device_put(
        load_safetensors_params(cfg.cand_ckpt, hero_ckpt_cfg, strict=True), sh
    )
    _lb_fn_hero = getattr(hero_cfg, "loop_boundary_stage", None)
    _has_lb0_hero = callable(_lb_fn_hero) and (_lb_fn_hero(0) is not None)
    if bool(cfg.tactical_only) and float(cfg.loop_kl_exit_thr) > 0.0:
        print(
            "[eval-search-tpu] WARNING: --loop-kl-exit-thr is disabled under --tactical-only "
            "(tactical roots are not gated by non-tactical close_margin; skipping d_kl_root).",
            flush=True,
        )
    tap_stage_km1: int | None = (
        _lb_fn_hero(hero_cfg.rec_loops - 2)
        if (
            (not bool(cfg.tactical_only))
            and float(cfg.loop_kl_exit_thr) > 0.0
            and _has_lb0_hero
            and hero_cfg.rec_loops >= 2
        )
        else None
    )
    use_loop_kl_exit = tap_stage_km1 is not None
    hero_packer = _make_rollout_packer(hero_cfg, rkops)
    hero_sw = jax.device_put(hero_packer(hero_p_raw), sh) if hero_packer is not None else None
    hero_fwd_p = (
        {**hero_p_raw, "_stacked_rollout_w": hero_sw}
        if (hero_sw is not None and use_loop_kl_exit)
        else (
            {
                **{
                    k: v
                    for k, v in hero_p_raw.items()
                    if k.startswith(("stem.", "event_gru.", "scorer.", "readout.", "belief."))
                },
                "_stacked_rollout_w": hero_sw,
            }
            if hero_sw is not None
            else hero_p_raw
        )
    )
    hero_inf = jax.jit(lambda p, sw: pack_eval_infer_params(p, hero_cfg, sw))(hero_p_raw, hero_sw)

    # Hook 2: optional distinct Stage-2 rollout loop count (--s2-rollout-rec-loops) while
    # keeping _hero_fwd_jit and _s2_vpub_jit at full hero_cfg.rec_loops.
    eff_s2_loops = (
        int(cfg.s2_rollout_rec_loops)
        if int(cfg.s2_rollout_rec_loops) > 0
        else int(hero_cfg.rec_loops)
    )
    s2_actor_cfg = (
        _apply_rec_loops(hero_ckpt_cfg, eff_s2_loops)
        if hero_ckpt_cfg.rec_core_len > 0
        else hero_cfg
    )
    if s2_actor_cfg != hero_cfg:
        s2_actor_packer = _make_rollout_packer(s2_actor_cfg, rkops)
        s2_actor_sw = (
            jax.device_put(s2_actor_packer(hero_p_raw), sh) if s2_actor_packer is not None else None
        )
        s2_actor_inf = jax.jit(lambda p, sw: pack_eval_infer_params(p, s2_actor_cfg, sw))(
            hero_p_raw, s2_actor_sw
        )
    else:
        s2_actor_packer = hero_packer
        s2_actor_inf = hero_inf

    privq_inf: Any = None
    privq_boot: Any = None
    if need_privq_model:
        privq_p_raw = jax.device_put(
            load_safetensors_params(cfg.privq_ckpt, privq_cfg, strict=True), sh
        )
        privq_packer = _make_rollout_packer(privq_cfg, privq_rkops)
        privq_sw = (
            jax.device_put(privq_packer(privq_p_raw), sh) if privq_packer is not None else None
        )
        if not skip_s1_eval:
            privq_inf = jax.jit(lambda p, sw: pack_eval_infer_params(p, privq_cfg, sw))(
                privq_p_raw, privq_sw
            )
        if need_privq_boot:
            privq_boot = jax.jit(lambda p, sw: pack_boot_val_infer_params(p, privq_cfg, sw))(
                privq_p_raw, privq_sw
            )

    vpub_boot: Any = None
    vpub_cfg: V72ModelConfig = hero_cfg
    vpub_rkops: dict[str, Any] = rkops
    if cfg.open_leaf_mode == "vpub_actor":
        vpub_ckpt_str = str(cfg.vpub_ckpt or "").strip()
        if vpub_ckpt_str:
            vpub_meta = load_safetensors_metadata(vpub_ckpt_str)
            vpub_wire_v = int(vpub_meta.get("wire_version", 6))
            if vpub_wire_v != wire_v:
                raise ValueError(
                    f"vpub_ckpt wire_version mismatch: {vpub_ckpt_str} has "
                    f"wire_version={vpub_wire_v}, expected wire_version={wire_v}"
                )
            vpub_ckpt_cfg = _resolve_ckpt_cfg(
                vpub_ckpt_str,
                "tiny" if cand_is_tiny else "auto",
                is_priv_qcritic=False,
                req_wire_v=wire_v,
            )
            vpub_cfg = _apply_rec_loops(vpub_ckpt_cfg, cfg.cand_rec_loops)
            vpub_rkops = _get_rkops(vpub_cfg.directed_graph_bias)
            vpub_packer = _make_rollout_packer(vpub_cfg, vpub_rkops)
            vpub_p_raw = jax.device_put(
                load_safetensors_params(vpub_ckpt_str, vpub_ckpt_cfg, strict=True), sh
            )
            vpub_sw = (
                jax.device_put(vpub_packer(vpub_p_raw), sh) if vpub_packer is not None else None
            )
            print(
                f"[eval-search-tpu] loaded Path C4 V_pub (--vpub-ckpt): {vpub_ckpt_str} "
                f"(rec_loops={int(vpub_cfg.rec_loops)})",
                flush=True,
            )
        else:
            skip_vh_meta = str(hero_meta.get("skip_actor_value_head", "")).strip().lower()
            vh_trained_meta = str(hero_meta.get("actor_value_head_trained", "")).strip().lower()
            vpub_trained_meta = str(hero_meta.get("vpub_trained", "")).strip().lower()
            if skip_vh_meta in ("1", "true", "yes") or vh_trained_meta in ("0", "false", "no"):
                print(
                    "[eval-search-tpu] WARNING: --open-leaf-mode=vpub_actor without --vpub-ckpt, "
                    "and hero checkpoint metadata indicates an untrained Actor ValueHead "
                    "(skip_actor_value_head=true)! Pass --vpub-ckpt <actor_vpub.safetensors> "
                    "to avoid uncalibrated open-leaf bootstrap values.",
                    flush=True,
                )
            elif (
                vpub_trained_meta != "true"
                and skip_vh_meta not in ("0", "false", "no")
                and vh_trained_meta not in ("1", "true", "yes")
            ):
                print(
                    "[eval-search-tpu] WARNING: --open-leaf-mode=vpub_actor without --vpub-ckpt, "
                    "and hero checkpoint metadata has no vpub_trained=true flag (RL actors trained "
                    "with default --skip-actor-value-head have an untrained ValueHead).",
                    flush=True,
                )
            vpub_p_raw, vpub_sw = hero_p_raw, hero_sw
        vpub_boot = jax.jit(lambda p, sw: pack_boot_val_infer_params(p, vpub_cfg, sw))(
            vpub_p_raw, vpub_sw
        )

    u4_np = np.asarray(payoff_vector(cfg.utility_mode, cfg.uma_lambda), dtype=np.float32)
    u4_d = jax.device_put(u4_np, sh)

    # G0..G3 Equilibrium Magnet: load explicit --eq-ckpt when beta_mag > 0; skip eq_fwd_jit cleanly
    # when beta_mag == 0.0 or eq_ckpt == "self" (zero redundant self-EQ forwards!).
    eq_ckpt_str = str(cfg.eq_ckpt or "").strip()
    eq_forward_wrapper: Callable[..., Any] | None = None
    eq_inf: Any = None
    eq_fwd_jit: Any = None
    if float(cfg.beta_mag) > 0.0 and not eq_ckpt_str and not cfg.allow_self_eq:
        raise ValueError(
            "evaluate_search_tpu: beta_mag > 0 requires --eq-ckpt <path> (or --eq-ckpt self / "
            "--allow-self-eq / --beta-mag 0.0) to prevent silent G0..G3 eq_logits=None collapse."
        )
    if float(cfg.beta_mag) > 0.0 and eq_ckpt_str and eq_ckpt_str.lower() != "self":
        eq_req_arch = (
            "tiny"
            if (cand_is_tiny and str(cfg.eq_arch).strip().lower() in ("", "auto"))
            else cfg.resolved_eq_arch()
        )
        eq_cfg = _resolve_ckpt_cfg(
            eq_ckpt_str, eq_req_arch, is_priv_qcritic=False, req_wire_v=wire_v
        )
        eq_rkops = _get_rkops(eq_cfg.directed_graph_bias)
        eq_p_raw = jax.device_put(load_safetensors_params(eq_ckpt_str, eq_cfg, strict=True), sh)
        eq_packer = _make_rollout_packer(eq_cfg, eq_rkops)
        eq_sw = jax.device_put(eq_packer(eq_p_raw), sh) if eq_packer is not None else None
        eq_inf = jax.jit(lambda p, sw: pack_eval_infer_params(p, eq_cfg, sw))(eq_p_raw, eq_sw)
        print(
            f"[eval-search-tpu] loaded equilibrium anchor (--eq-ckpt): {eq_ckpt_str}",
            flush=True,
        )

        @jax.jit
        def _eq_fwd_jit(
            e_inf: Any,
            tok_u16: jax.Array,
            ev: jax.Array,
            el: jax.Array,
            db: jax.Array,
            lc: jax.Array,
            tok_ext_u16: jax.Array | None = None,
            cand_feat_u16: jax.Array | None = None,
        ) -> jax.Array:
            out = forward_model(
                eval_infer_params_to_dict(e_inf),
                eq_cfg,
                lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
                tokens_ext_bf16=(
                    lax.bitcast_convert_type(tok_ext_u16, jnp.bfloat16)
                    if tok_ext_u16 is not None
                    else None
                ),
                events_u32=ev,
                event_lens=el,
                desc_bk=db,
                cand_feat_bf16=(
                    lax.bitcast_convert_type(cand_feat_u16, jnp.bfloat16)
                    if cand_feat_u16 is not None
                    else None
                ),
                legal_counts=lc,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=eq_rkops,
            )
            assert out.action_logits is not None
            return out.action_logits.astype(jnp.float32)

        eq_fwd_jit = _eq_fwd_jit

        def _eq_wrapper(
            tok_d: jax.Array,
            ev_d: jax.Array,
            el_d: jax.Array,
            db_d: jax.Array,
            lc_d: jax.Array,
            tok_ext_d: jax.Array | None = None,
            cand_feat_d: jax.Array | None = None,
        ) -> jax.Array:
            if tok_ext_d is not None and cand_feat_d is not None:
                return _eq_fwd_jit(eq_inf, tok_d, ev_d, el_d, db_d, lc_d, tok_ext_d, cand_feat_d)
            return _eq_fwd_jit(eq_inf, tok_d, ev_d, el_d, db_d, lc_d)

        eq_forward_wrapper = _eq_wrapper

    # Pluribus Multi-Style Opponent Rollout Models (--rollout-style-ckpts CSV).
    style_infs: list[Any] = []
    style_ckpts = cfg.parsed_style_ckpts()
    if style_ckpts:
        style_req_arch = (
            "tiny"
            if (cand_is_tiny and str(cfg.rollout_style_arch).strip().lower() in ("", "auto"))
            else cfg.resolved_style_arch()
        )
        for s_path in style_ckpts:
            style_ckpt_cfg = _resolve_ckpt_cfg(
                s_path, style_req_arch, is_priv_qcritic=False, req_wire_v=wire_v
            )
            if style_ckpt_cfg != hero_ckpt_cfg:
                raise ValueError(
                    f"rollout_style ckpt {s_path!r} resolved config {style_ckpt_cfg!r} must match "
                    f"hero config {hero_ckpt_cfg!r} to reuse compiled Stage-2 actor JITs with zero shape churn."
                )
            sp_raw = jax.device_put(
                load_safetensors_params(s_path, style_ckpt_cfg, strict=True), sh
            )
            sp_sw = (
                jax.device_put(s2_actor_packer(sp_raw), sh) if s2_actor_packer is not None else None
            )
            style_infs.append(
                jax.jit(lambda p, sw, _sc=s2_actor_cfg: pack_eval_infer_params(p, _sc, sw))(
                    sp_raw, sp_sw
                )
            )
        print(
            f"[eval-search-tpu] loaded {len(style_infs)} Pluribus rollout style(s): {style_ckpts}",
            flush=True,
        )

    use_bnet = bool(cfg.bnet_ckpt.strip())
    bnet_params: Any = None
    bnet_sample_jit: Any = None
    if use_bnet:
        from hydra3_tpu.bnet_tpu import (
            bnet_v73_log_prob,
            bnet_v73_sample_worlds,
            load_bnet_v73_safetensors,
        )

        bnet_p_raw, bnet_cfg, bnet_meta = load_bnet_v73_safetensors(
            cfg.bnet_ckpt.strip(), strict=True
        )
        bnet_wire_v = int(bnet_meta.get("wire_version", 6))
        if bnet_wire_v != wire_v:
            raise ValueError(
                f"bnet_ckpt wire_version mismatch: {cfg.bnet_ckpt.strip()} has "
                f"wire_version={bnet_wire_v}, expected wire_version={wire_v}"
            )
        if bnet_cfg.enc_dim != hero_cfg.width:
            raise ValueError(f"B-Net enc_dim={bnet_cfg.enc_dim} != Actor width={hero_cfg.width}")
        bnet_params = jax.device_put(bnet_p_raw, sh)
        k_w_static = cfg.resolved_k1_worlds()
        # P1-12: align def_n_static to % 4 so both main & def batches stay % 32 for Pallas B-Net.
        def_n_static = _resolve_defensive_count(k_w_static, float(cfg.opd_defensive_anchor_frac))
        k_main_static = k_w_static - def_n_static

        @jax.jit
        def _bnet_sample_jit(
            bn_p: Any,
            seed_u32: jax.Array,
            enc_final: jax.Array,
            tok_u16: jax.Array,
            row_sums: jax.Array,
            col_sums: jax.Array,
            b2w_logits: jax.Array,
            rii_masks: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            rng_key = jax.random.PRNGKey(seed_u32) if seed_u32.ndim == 0 else seed_u32
            g_sz = enc_final.shape[0]
            tok_bf = (
                lax.bitcast_convert_type(tok_u16, jnp.bfloat16)
                if tok_u16.dtype == jnp.uint16
                else tok_u16.astype(jnp.bfloat16)
            )
            half_bf = jnp.bfloat16(0.5)
            # P0-03: OR C++ riichi_mask with public token bit so riichi_declared claim turns fire.
            opp_rii_tok = tok_bf[:, 35:38, 94] > half_bf
            opp_rii_cpp = (
                (rii_masks.astype(jnp.int32)[:, None] >> jnp.arange(3, dtype=jnp.int32)[None, :])
                & jnp.int32(1)
            ) != 0
            opp_rii = opp_rii_tok | opp_rii_cpp
            gb_base = (
                jnp.stack([tok_bf[:, 0:34, 28], tok_bf[:, 0:34, 34], tok_bf[:, 0:34, 40]], axis=1)
                > half_bf
            )
            gb_pass = jnp.swapaxes(tok_bf[:, 0:34, 96:99], 1, 2) > half_bf
            gb = gb_base | gb_pass
            ex = tok_bf[:, 0:34, 12] > half_bf
            if def_n_static <= 0:
                s_all = bnet_v73_sample_worlds(
                    bn_p,
                    bnet_cfg,
                    rng_key,
                    enc_final,
                    row_sums,
                    col_sums,
                    num_worlds_per_state=k_w_static,
                    b2_wait_logits=b2w_logits,
                    opp_riichi=opp_rii,
                    genbutsu_mask=gb,
                    exhausted_mask=ex,
                    temperature=1.0,
                    wait_temperature=1.0,
                )
                return (
                    s_all.worlds.reshape(g_sz, k_w_static, 4, 37),
                    jnp.zeros((g_sz, k_w_static), dtype=jnp.float32),
                )

            k1, k2 = jax.random.split(rng_key, 2)
            s_main = bnet_v73_sample_worlds(
                bn_p,
                bnet_cfg,
                k1,
                enc_final,
                row_sums,
                col_sums,
                num_worlds_per_state=k_main_static,
                b2_wait_logits=b2w_logits,
                opp_riichi=opp_rii,
                genbutsu_mask=gb,
                exhausted_mask=ex,
                temperature=1.0,
                wait_temperature=1.0,
            )
            s_def = bnet_v73_sample_worlds(
                bn_p,
                bnet_cfg,
                k2,
                enc_final,
                row_sums,
                col_sums,
                num_worlds_per_state=def_n_static,
                b2_wait_logits=b2w_logits,
                opp_riichi=opp_rii,
                genbutsu_mask=gb,
                exhausted_mask=ex,
                temperature=_DEFENSIVE_WORLD_TEMP,
                wait_temperature=_DEFENSIVE_WAIT_TEMP,
            )
            lp_m_def = bnet_v73_log_prob(
                bn_p,
                bnet_cfg,
                jnp.repeat(enc_final, k_main_static, axis=0),
                s_main.worlds,
                s_main.wait_u,
                jnp.repeat(row_sums, k_main_static, axis=0),
                jnp.repeat(col_sums, k_main_static, axis=0),
                b2_wait_logits=jnp.repeat(b2w_logits, k_main_static, axis=0),
                opp_riichi=jnp.repeat(opp_rii, k_main_static, axis=0),
                genbutsu_mask=jnp.repeat(gb, k_main_static, axis=0),
                exhausted_mask=jnp.repeat(ex, k_main_static, axis=0),
                temperature=_DEFENSIVE_WORLD_TEMP,
                wait_temperature=_DEFENSIVE_WAIT_TEMP,
            ).log_prob
            lp_d_tgt = bnet_v73_log_prob(
                bn_p,
                bnet_cfg,
                jnp.repeat(enc_final, def_n_static, axis=0),
                s_def.worlds,
                s_def.wait_u,
                jnp.repeat(row_sums, def_n_static, axis=0),
                jnp.repeat(col_sums, def_n_static, axis=0),
                b2_wait_logits=jnp.repeat(b2w_logits, def_n_static, axis=0),
                opp_riichi=jnp.repeat(opp_rii, def_n_static, axis=0),
                genbutsu_mask=jnp.repeat(gb, def_n_static, axis=0),
                exhausted_mask=jnp.repeat(ex, def_n_static, axis=0),
                temperature=1.0,
                wait_temperature=1.0,
            ).log_prob
            worlds = jnp.concatenate(
                [
                    s_main.worlds.reshape(g_sz, k_main_static, 4, 37),
                    s_def.worlds.reshape(g_sz, def_n_static, 4, 37),
                ],
                axis=1,
            )
            lp_tgt = jnp.concatenate(
                [
                    s_main.log_prob.reshape(g_sz, k_main_static),
                    lp_d_tgt.reshape(g_sz, def_n_static),
                ],
                axis=1,
            )
            lp_def = jnp.concatenate(
                [
                    lp_m_def.reshape(g_sz, k_main_static),
                    s_def.log_prob.reshape(g_sz, def_n_static),
                ],
                axis=1,
            )
            log_1mr = jnp.float32(math.log(float(k_main_static) / float(k_w_static)))
            log_r = jnp.float32(math.log(float(def_n_static) / float(k_w_static)))
            log_q_mix = jnp.logaddexp(log_1mr + lp_tgt, log_r + lp_def)
            ll_is = jnp.where(jnp.isfinite(lp_tgt - log_q_mix), lp_tgt - log_q_mix, 0.0)
            return worlds, ll_is

        bnet_sample_jit = _bnet_sample_jit

    # Path C1 InfoNCE World Rescorer (lazily imported ONLY when --infonce-rescorer-ckpt is set).
    infonce_ckpt_str = str(cfg.infonce_rescorer_ckpt or "").strip()
    k1_w_ic = cfg.resolved_k1_worlds()
    if infonce_ckpt_str and int(cfg.k_prop) <= k1_w_ic:
        raise ValueError(
            f"--infonce-rescorer-ckpt={infonce_ckpt_str!r} requires --k-prop > k1_worlds "
            f"(got k_prop={int(cfg.k_prop)}, k1_worlds={k1_w_ic}, k_worlds={int(cfg.k_worlds)})"
        )
    use_infonce = bool(infonce_ckpt_str) and (int(cfg.k_prop) > k1_w_ic)
    infonce_params: Any = None
    infonce_score_jit: Any = None
    ic_use_physics: bool = False
    ic_meta_loaded: dict[str, str] | None = None
    if infonce_ckpt_str:
        from hydra3_tpu.infonce_rescorer import load_infonce_rescorer, score_worlds

        ic_p_raw, ic_cfg, ic_meta = load_infonce_rescorer(infonce_ckpt_str)
        ic_meta_loaded = dict(ic_meta)
        if int(ic_cfg.actor_width) != int(hero_cfg.width):
            raise ValueError(
                f"infonce_rescorer_ckpt actor_width mismatch: {infonce_ckpt_str} has "
                f"actor_width={int(ic_cfg.actor_width)}, expected hero width={int(hero_cfg.width)}"
            )
        ic_wire_v = int(ic_meta.get("wire_version", 6))
        if ic_wire_v != wire_v:
            raise ValueError(
                f"infonce_rescorer_ckpt wire_version mismatch: {infonce_ckpt_str} has "
                f"wire_version={ic_wire_v}, expected wire_version={wire_v}"
            )
        if "defensive_frac" in ic_meta:
            ic_def_frac = float(ic_meta["defensive_frac"])
            if abs(ic_def_frac - float(cfg.opd_defensive_anchor_frac)) > 1.0e-3:
                print(
                    f"[eval-search-tpu] WARNING: InfoNCE checkpoint defensive_frac="
                    f"{ic_def_frac:.4f} differs from runtime --opd-defensive-anchor-frac="
                    f"{float(cfg.opd_defensive_anchor_frac):.4f}.",
                    flush=True,
                )
        if "defensive_temp" in ic_meta:
            ic_def_temp = float(ic_meta["defensive_temp"])
            if abs(ic_def_temp - float(_DEFENSIVE_WORLD_TEMP)) > 1.0e-3:
                print(
                    f"[eval-search-tpu] WARNING: InfoNCE checkpoint defensive_temp="
                    f"{ic_def_temp:.4f} differs from runtime defensive_temp="
                    f"{float(_DEFENSIVE_WORLD_TEMP):.4f}.",
                    flush=True,
                )
        ic_use_physics = bool(getattr(ic_cfg, "use_physics_feats", False))
        if ic_use_physics and search_pool is None:
            import _mahcu_tpu_ext as mext_ic_chk  # type: ignore[import-not-found]

            if not hasattr(mext_ic_chk, "compute_world_physics_batch"):
                raise RuntimeError(
                    f"infonce_rescorer_ckpt={infonce_ckpt_str!r} requires physics features "
                    "(use_physics_feats=True), but `_mahcu_tpu_ext.compute_world_physics_batch` "
                    "is missing in this build."
                )
        infonce_params = jax.device_put(ic_p_raw, sh)
        print(
            f"[eval-search-tpu] loaded Path C1 InfoNCE rescorer: {infonce_ckpt_str} "
            f"(k_prop={int(cfg.k_prop)} -> k1={k1_w_ic}, k2={int(cfg.k_worlds)}, "
            f"temp={float(cfg.infonce_temp):.3f}, physics={int(ic_use_physics)})",
            flush=True,
        )

        if ic_use_physics:

            @jax.jit
            def _infonce_score_phys_jit(
                ic_p: Any,
                enc_hero: jax.Array,
                worlds_4x37: jax.Array,
                world_phys_u32: jax.Array,
            ) -> jax.Array:
                return score_worlds(
                    ic_p,
                    ic_cfg,
                    enc_hero,
                    worlds_4x37,
                    world_phys_u32=world_phys_u32,
                    dropout_rate=0.0,
                    rng=None,
                ).astype(jnp.float32)

            infonce_score_jit = _infonce_score_phys_jit
        else:

            @jax.jit
            def _infonce_score_jit(
                ic_p: Any, enc_hero: jax.Array, worlds_4x37: jax.Array
            ) -> jax.Array:
                return score_worlds(
                    ic_p, ic_cfg, enc_hero, worlds_4x37, dropout_rate=0.0, rng=None
                ).astype(jnp.float32)

            infonce_score_jit = _infonce_score_jit

    eff_b2_bias = cfg.resolved_b2_logit_bias(hero_meta=hero_meta, ic_meta=ic_meta_loaded)
    if cfg.b2_logit_bias is None:
        cfg = replace(cfg, b2_logit_bias=eff_b2_bias)

    class _TapRolloutMegaProxy:
        """Zero-copy trace-time proxy capturing `tap_sb` from `rollout_mega_6l.run_prestacked_sb`."""

        def __init__(self, orig: Any, stage_idx: int, sink: list[jax.Array]) -> None:
            self._orig = orig
            self._stage_idx = int(stage_idx)
            self._sink = sink

        def __getattr__(self, name: str) -> Any:
            return getattr(self._orig, name)

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return self._orig(*args, **kwargs)

        def run_prestacked_sb(self, sw: Any, c: Any, r0_sb: jax.Array, **kwargs: Any) -> jax.Array:
            res = self._orig.run_prestacked_sb(
                sw, c, r0_sb, tap_stages=(self._stage_idx,), **kwargs
            )
            if isinstance(res, tuple) and len(res) == 2:
                enc_sb, tap_tup = res
                if isinstance(tap_tup, (tuple, list)) and len(tap_tup) > 0:
                    self._sink.append(tap_tup[0])
                elif tap_tup is not None:
                    self._sink.append(tap_tup)
                return enc_sb
            return res

    @jax.jit
    def _hero_fwd_jit(
        h_params: Any,
        tok_u16: jax.Array,
        ev: jax.Array,
        el: jax.Array,
        db: jax.Array,
        lc: jax.Array,
        tok_ext_u16: jax.Array | None = None,
        cand_feat_u16: jax.Array | None = None,
    ) -> dict[str, jax.Array]:
        tok_bf = lax.bitcast_convert_type(tok_u16, jnp.bfloat16)
        tok_ext_bf = (
            lax.bitcast_convert_type(tok_ext_u16, jnp.bfloat16) if tok_ext_u16 is not None else None
        )
        cf_bf = (
            lax.bitcast_convert_type(cand_feat_u16, jnp.bfloat16)
            if cand_feat_u16 is not None
            else None
        )
        b_sz = tok_bf.shape[0]
        fwd_extra_kw: dict[str, Any] = {}
        eff_h_ops = rkops
        tap_sink: list[jax.Array] = []
        if use_loop_kl_exit:
            assert tap_stage_km1 is not None
            if _fn_accepts_kwarg(forward_model, "tap_stage"):
                fwd_extra_kw["tap_stage"] = tap_stage_km1
            else:
                rm_op = rkops.get("rollout_mega_6l")
                if (
                    rm_op is not None
                    and hasattr(rm_op, "run_prestacked_sb")
                    and _fn_accepts_kwarg(rm_op.run_prestacked_sb, "tap_stages")
                ):
                    eff_h_ops = dict(rkops)
                    eff_h_ops["rollout_mega_6l"] = _TapRolloutMegaProxy(
                        rm_op, tap_stage_km1, tap_sink
                    )
        out = forward_model(
            h_params,
            hero_cfg,
            tok_bf,
            tokens_ext_bf16=tok_ext_bf,
            events_u32=ev,
            event_lens=el,
            desc_bk=db,
            cand_feat_bf16=cf_bf,
            legal_counts=lc,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=False,
            kernel_ops=eff_h_ops,
            **fwd_extra_kw,
        )
        assert out.action_logits is not None
        lg_k = out.action_logits.astype(jnp.float32)
        res: dict[str, jax.Array] = {"action_logits": lg_k}
        if use_loop_kl_exit:
            assert tap_stage_km1 is not None
            tap_raw: jax.Array | None = getattr(out, "loop_tap", None)
            if tap_raw is None:
                tap_raw = getattr(out, "tap_encoded", None)
            if tap_raw is None and tap_sink:
                tap_raw = tap_sink[0]
            if tap_raw is None and _fn_accepts_kwarg(backbone_forward, "tap_stage"):
                bb_tap = backbone_forward(
                    h_params,
                    hero_cfg,
                    tok_bf,
                    events_u32=ev,
                    event_lens=el,
                    tokens_ext_bf16=tok_ext_bf,
                    kernel_ops=rkops,
                    tap_stage=tap_stage_km1,
                )
                if isinstance(bb_tap, tuple) and len(bb_tap) == 2:
                    tap_raw = bb_tap[1]
            if tap_raw is not None:
                # Both `rollout_mega_6l` and `backbone_forward` return final-normed true
                # `with_rec_loops(K-1)` `enc_tap` directly (no duplicate final RMSNorm).
                tap_norm = tap_raw
                all_k_fn = rkops.get("edit_scorer_all_k")
                has_v73_sc = (
                    ("scorer.w_hero_seat" in h_params)
                    or ("scorer.chi_geom_emb" in h_params)
                    or ("scorer.w_cand_feat" in h_params)
                )
                ak_v73 = (all_k_fn is not None) and _fn_accepts_kwarg(all_k_fn, "cand_feat_bf16")
                ak_qp = (all_k_fn is not None) and _fn_accepts_kwarg(all_k_fn, "skip_q_pub_head")
                use_ak = (all_k_fn is not None) and (
                    (not (has_v73_sc or cf_bf is not None)) or ak_v73
                )
                use_cd_v = (
                    (not hero_cfg.is_priv_qcritic)
                    and ("scorer.w_cand_direct" in h_params)
                    and (cf_bf is not None)
                )
                cfg_ak = replace(hero_cfg, logit_softcap=0.0) if use_cd_v else hero_cfg
                if (
                    int(tap_norm.shape[1]) != SEQ_LEN
                    and use_ak
                    and all_k_fn is not None
                    and _fn_accepts_kwarg(all_k_fn, "enc_sb")
                ):
                    ak_kw: dict[str, Any] = {}
                    if ak_v73 and cf_bf is not None:
                        ak_kw["cand_feat_bf16"] = cf_bf
                    if ak_qp:
                        ak_kw["skip_q_pub_head"] = True
                    lg_km1_raw, _, _ = all_k_fn(
                        h_params,
                        cfg_ak,
                        None,
                        None,
                        None,
                        desc_bk=db,
                        legal_counts=lc,
                        return_dense_bk=True,
                        enc_sb=tap_norm,
                        orig_B=b_sz,
                        **ak_kw,
                    )
                    if use_cd_v:
                        assert cf_bf is not None
                        lg_km1_raw = _apply_cand_direct_post_vmem(
                            h_params,
                            hero_cfg,
                            lg_km1_raw,
                            desc_bk=db,
                            desc_i8=None,
                            cand_game_id=None,
                            cand_offsets=None,
                            legal_counts=lc,
                            cand_feat_bf16=cf_bf,
                            batch_size=b_sz,
                        )
                else:
                    tap_b39 = _unpack_encoded_b39(tap_norm, b_sz)
                    lg_km1_raw, _, _ = edit_scorer_forward(
                        h_params,
                        hero_cfg,
                        tap_b39,
                        None,
                        None,
                        desc_bk=db,
                        cand_feat_bf16=cf_bf,
                        legal_counts=lc,
                        return_dense_bk=True,
                        skip_q_pub_head=True,
                        custom_gather_fn=rkops.get("edit_scorer_gather"),
                    )
                lg_km1 = lg_km1_raw.astype(jnp.float32)
                valid_bk = jnp.arange(32, dtype=jnp.int32)[None, :] < lc.astype(jnp.int32)[:, None]
                lp_k = jnp.where(
                    valid_bk,
                    jax.nn.log_softmax(jnp.where(valid_bk, lg_k, jnp.float32(-1.0e30)), axis=-1),
                    jnp.float32(-1.0e30),
                )
                lp_km1 = jnp.where(
                    valid_bk,
                    jax.nn.log_softmax(jnp.where(valid_bk, lg_km1, jnp.float32(-1.0e30)), axis=-1),
                    jnp.float32(-1.0e30),
                )
                pi_k = jnp.where(valid_bk, jnp.exp(lp_k), jnp.float32(0.0))
                res["d_kl_root"] = jnp.maximum(
                    jnp.sum(jnp.where(valid_bk, pi_k * (lp_k - lp_km1), jnp.float32(0.0)), axis=-1),
                    jnp.float32(0.0),
                )
            else:
                res["d_kl_root"] = jnp.zeros((b_sz,), dtype=jnp.float32)
        if use_bnet:
            if out.b2_wait_logits is not None:
                res["b2_wait_logits"] = out.b2_wait_logits.astype(jnp.float32)
            res["encoded"] = _unpack_encoded_b39(out.encoded, b_sz)
        else:
            if out.b1_logits is not None:
                res["b1_probs"] = _b1_sinkhorn_probs(out.b1_logits, tok_bf)
            if out.b2_wait_logits is not None:
                res["b2_wait_probs"] = jax.nn.sigmoid(out.b2_wait_logits.astype(jnp.float32))
            if use_infonce:
                res["encoded"] = _unpack_encoded_b39(out.encoded, b_sz)
        return res

    @jax.jit
    def _s2_actor_jit(
        h_inf: Any,
        tok_u16: jax.Array,
        ev: jax.Array,
        el: jax.Array,
        db: jax.Array,
        lc: jax.Array,
        ban_rii: jax.Array,
        tok_ext_u16: jax.Array | None = None,
        cand_feat_u16: jax.Array | None = None,
    ) -> jax.Array:
        lc_safe = jnp.maximum(lc.astype(jnp.int32), jnp.int32(1))
        out = forward_model(
            eval_infer_params_to_dict(h_inf),
            s2_actor_cfg,
            lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
            tokens_ext_bf16=(
                lax.bitcast_convert_type(tok_ext_u16, jnp.bfloat16)
                if tok_ext_u16 is not None
                else None
            ),
            events_u32=ev,
            event_lens=el,
            desc_bk=db,
            cand_feat_bf16=(
                lax.bitcast_convert_type(cand_feat_u16, jnp.bfloat16)
                if cand_feat_u16 is not None
                else None
            ),
            legal_counts=lc_safe,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops=rkops,
        )
        assert out.action_logits is not None
        valid = jnp.arange(32, dtype=jnp.int32)[None, :] < lc_safe[:, None]
        is_rii_a = (db[:, :, _DESC_COL_KIND] == jnp.int8(_KIND_RIICHI_DISCARD)) | (
            db[:, :, _DESC_COL_DECLARE_RIICHI] > jnp.int8(0)
        )
        non_rii_ok = valid & (~is_rii_a)
        apply_ban = ban_rii.astype(jnp.bool_) & jnp.any(non_rii_ok, axis=-1)
        eff_valid = jnp.where(apply_ban[:, None], non_rii_ok, valid)
        return jnp.argmax(
            jnp.where(eff_valid, out.action_logits.astype(jnp.float32), jnp.float32(-1.0e30)),
            axis=-1,
        ).astype(jnp.int32)

    @jax.jit
    def _s2_boot_jit(
        qb_inf: Any,
        tok_u16: jax.Array,
        priv_u16: jax.Array,
        ev: jax.Array,
        el: jax.Array,
        rel_hero: jax.Array,
        tok_ext_u16: jax.Array | None = None,
    ) -> jax.Array:
        out = forward_model(
            boot_val_infer_params_to_dict(qb_inf),
            privq_cfg,
            lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
            tokens_priv_extra_bf16=lax.bitcast_convert_type(priv_u16, jnp.bfloat16),
            tokens_ext_bf16=(
                lax.bitcast_convert_type(tok_ext_u16, jnp.bfloat16)
                if tok_ext_u16 is not None
                else None
            ),
            events_u32=ev,
            event_lens=el,
            skip_belief_heads=True,
            kernel_ops=privq_rkops,
        )
        assert out.rank4_logits is not None
        rp = jax.nn.softmax(out.rank4_logits.astype(jnp.float32), axis=-1)
        idx = jnp.arange(rel_hero.shape[0], dtype=jnp.int32)
        return jnp.einsum("nr,r->n", rp[idx, rel_hero & 3], u4_d)

    @jax.jit
    def _s2_vpub_jit(
        vp_inf: Any,
        tok_u16: jax.Array,
        ev: jax.Array,
        el: jax.Array,
        tok_ext_u16: jax.Array | None = None,
    ) -> jax.Array:
        out = forward_model(
            boot_val_infer_params_to_dict(vp_inf),
            vpub_cfg,
            lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
            tokens_ext_bf16=(
                lax.bitcast_convert_type(tok_ext_u16, jnp.bfloat16)
                if tok_ext_u16 is not None
                else None
            ),
            events_u32=ev,
            event_lens=el,
            skip_value_head=False,
            skip_belief_heads=True,
            kernel_ops=vpub_rkops,
        )
        assert out.rank4_logits is not None
        rp = jax.nn.softmax(out.rank4_logits.astype(jnp.float32), axis=-1)
        return jnp.einsum("nsr,r->ns", rp, u4_d)

    def _actor_fwd_wrapper(
        tok: np.ndarray,
        ev: np.ndarray,
        el: np.ndarray,
        db: np.ndarray,
        lc: np.ndarray,
        tok_ext: np.ndarray | None = None,
        cand_feat: np.ndarray | None = None,
    ) -> dict[str, Any]:
        if tok_ext is not None and cand_feat is not None:
            args_d = jax.device_put((tok, ev, el, db, lc, tok_ext, cand_feat), sh)
            return _hero_fwd_jit(hero_fwd_p, *args_d)
        tok_d, ev_d, el_d, db_d, lc_d = jax.device_put((tok, ev, el, db, lc), sh)
        return _hero_fwd_jit(hero_fwd_p, tok_d, ev_d, el_d, db_d, lc_d)

    k1_w_cfg = cfg.resolved_k1_worlds()
    k2_w_cfg = int(cfg.k_worlds)
    k1_s1_cfg = 1 if (cfg.oracle_belief and not skip_s1_eval) else k1_w_cfg
    if skip_s1_eval:
        stage1_fn: Callable[..., Any] | None = None
    elif is_v73:
        ro_ops_s1 = dict(privq_rkops)

        @jax.jit
        def _stage1_privq_v73_fn(
            q_inf: Any,
            tok_pub_g: jax.Array,
            ev_g: jax.Array,
            el_g: jax.Array,
            desc_g: jax.Array,
            lc_g: jax.Array,
            priv_wave: jax.Array,
            tok_ext_g: jax.Array | None = None,
            cand_feat_g: jax.Array | None = None,
        ) -> jax.Array:
            p_dict = eval_infer_params_to_dict(q_inf) if not isinstance(q_inf, dict) else q_inf
            g_roots = int(tok_pub_g.shape[0])
            priv_flat = priv_wave.reshape(g_roots * k1_s1_cfg, SEQ_LEN, PRIV_EXTRA_COLS)
            ops_bcast = dict(ro_ops_s1)
            ev_pass: jax.Array | None = None
            el_pass: jax.Array | None = None
            if privq_cfg.enable_event_gru:
                eg_args = (ev_g, el_g) + tuple(p_dict[k] for k in _EVENT_GRU_KEYS)
                want_retro = bool(privq_cfg.retro_event_pool)
                eg_f = ro_ops_s1.get("event_gru_fused")
                eg_f_eff = (
                    eg_f.retro
                    if (want_retro and eg_f is not None and hasattr(eg_f, "retro"))
                    else eg_f
                )
                eg_op_40: Any = None
                if "event_gru_fused_40" in ro_ops_s1:
                    cand_40 = ro_ops_s1["event_gru_fused_40"]
                    if bool(getattr(cand_40, "retro_event_pool", False)) == want_retro:
                        eg_op_40 = cand_40
                    elif want_retro and hasattr(cand_40, "retro"):
                        cand_r = cand_40.retro
                        if bool(getattr(cand_r, "retro_event_pool", False)) == want_retro:
                            eg_op_40 = cand_r
                if (
                    eg_op_40 is None
                    and eg_f_eff is not None
                    and bool(getattr(eg_f_eff, "retro_event_pool", False)) == want_retro
                    and hasattr(eg_f_eff, "padded_40")
                ):
                    eg_op_40 = eg_f_eff.padded_40
                if eg_op_40 is not None:
                    eg_g_40 = eg_op_40(*eg_args)[:g_roots]
                else:
                    eg_f_fwd = (
                        eg_f_eff
                        if (
                            eg_f_eff is not None
                            and bool(getattr(eg_f_eff, "retro_event_pool", False)) == want_retro
                        )
                        else None
                    )
                    eg_g_39 = event_gru_forward(
                        p_dict,
                        ev_g,
                        el_g,
                        custom_gru_fn=ro_ops_s1.get("event_gru_recurrence"),
                        custom_gru_tb_fn=ro_ops_s1.get("event_gru_tb"),
                        custom_gru_fused_fn=eg_f_fwd,
                        retro_event_pool=want_retro,
                    )
                    z0 = jnp.zeros((), dtype=eg_g_39.dtype)
                    eg_g_40 = jnp.pad(eg_g_39, ((0, 0), (0, 1), (0, 0)), constant_values=z0)
                eg_wave_40 = jnp.repeat(eg_g_40, k1_s1_cfg, axis=0)
                eg_wave_39 = eg_wave_40[:, :SEQ_LEN, :]
                from hydra3_tpu.search_opd_tpu import _CachedEventGruOp

                bcast_40 = _CachedEventGruOp(eg_wave_40, retro_event_pool=want_retro)
                bcast_39 = _CachedEventGruOp(
                    eg_wave_39, retro_event_pool=want_retro, padded_40=bcast_40
                )
                ops_bcast["event_gru_fused_40"] = bcast_40
                ops_bcast["event_gru_fused"] = bcast_39
                ev_pass, el_pass = ev_g, el_g
            out = forward_model(
                p_dict,
                privq_cfg,
                jnp.repeat(tok_pub_g[:, :, :PUBLIC_WIRE_WIDTH], k1_s1_cfg, axis=0),
                tokens_priv_extra_bf16=priv_flat,
                tokens_ext_bf16=(
                    jnp.repeat(tok_ext_g, k1_s1_cfg, axis=0) if tok_ext_g is not None else None
                ),
                events_u32=ev_pass,
                event_lens=el_pass,
                desc_bk=jnp.repeat(desc_g, k1_s1_cfg, axis=0),
                cand_feat_bf16=(
                    jnp.repeat(cand_feat_g, k1_s1_cfg, axis=0) if cand_feat_g is not None else None
                ),
                legal_counts=jnp.repeat(lc_g, k1_s1_cfg, axis=0),
                return_dense_bk=True,
                u4=u4_d,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=ops_bcast,
            )
            assert out.action_logits is not None
            return out.action_logits.astype(jnp.float32).reshape(g_roots, k1_s1_cfg, 32)

        stage1_fn = _stage1_privq_v73_fn
    else:
        stage1_fn = make_stage1_privq_broadcast_fn(
            privq_cfg, num_worlds=k1_s1_cfg, kernel_ops=privq_rkops, u4=u4_d
        )
    pool_obj = eval_pool if eval_pool is not None else create_ext_eval_pool(ext_cfg, is_cpu=is_cpu)
    min_s2_lanes = max(16, k2_w_cfg * int(cfg.shortlist_m))
    s2_cap = max(int(cfg.wave_size), min_s2_lanes) if (not is_cpu) else min_s2_lanes
    s2_buckets = _resolve_s2_buckets(s2_cap)
    s2_actor_flat_words: dict[int, int] = {}
    s2_boot_flat_words: dict[int, int] = {}
    adapter: Any = search_pool
    if adapter is None:
        import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]

        if getattr(mext, "BeliefSearchPool", None) is None:
            raise RuntimeError("`_mahcu_tpu_ext.BeliefSearchPool` missing in this build.")
        n_thr = _resolve_belief_search_threads(int(cfg.num_threads))
        if is_v73:
            sp_cpp = mext.BeliefSearchPool(
                cfg.tables_dir, batch_size=max(512, s2_cap), num_threads=n_thr, wire_version=wire_v
            )
        else:
            sp_cpp = mext.BeliefSearchPool(
                cfg.tables_dir, batch_size=max(512, s2_cap), num_threads=n_thr
            )
        vgrp_path = _resolve_vgrp_ckpt_path(cfg.vgrp_ckpt, hero_cfg.preset)
        vgrp_mlp: Any = None
        if vgrp_path:
            if hasattr(sp_cpp, "load_vgrp"):
                sp_cpp.load_vgrp(vgrp_path)
                print(f"[eval-search-tpu] loaded V_GRP H3GRP2: {vgrp_path}", flush=True)
                vgrp_mlp = vgrp_path
            h3grp_cls = getattr(mext, "H3Grp2Mlp", None)
            if h3grp_cls is not None:
                vgrp_mlp = h3grp_cls()
                vgrp_mlp.load_file(vgrp_path)
        elif cfg.open_leaf_mode == "vgrp_only":
            raise RuntimeError(
                "--open-leaf-mode vgrp_only requires --vgrp-ckpt or auto-detected "
                "v7/v7.2/assets/vgrp_h3grp2*.bin"
            )
        s2_actor_flat_jits: dict[int, Callable[..., Any]] = {}
        s2_boot_flat_jits: dict[int, Callable[..., Any]] = {}
        s2_vpub_flat_jits: dict[int, Callable[..., Any]] = {}
        s2_pub_split_specs: dict[int, _FlatPubSplitSpec] = {}
        s2_boot_split_specs: dict[int, _FlatBootSplitSpec] = {}
        fps_fn = getattr(mext, "flat_part_slices", None)
        fbs_fn = getattr(mext, "flat_boot_slices", None)
        if fps_fn is not None:
            for b_sz in s2_buckets:
                if b_sz < 16:
                    continue
                b_slices = _call_slices_fn(fps_fn, b_sz, 0, wire_version=wire_v)
                total_pub_u32 = int(b_slices["total_words"][1])
                s2_actor_flat_words[b_sz] = total_pub_u32
                s_mt = _flat_slice_start(b_slices, "maj_tok_u16")
                n_tok_s2 = (b_sz * 39 * 128) // 2
                n_ext_s2 = (b_sz * 39 * TOK_EXT_COLS_V73) // 2
                n_cf_s2 = (b_sz * 32 * CAND_FEAT_COLS_V73) // 2
                s_mext = (
                    _flat_slice_start(b_slices, "maj_tok_ext_u16")
                    if (is_v73 and _flat_slice_span(b_slices, "maj_tok_ext_u16") >= n_ext_s2)
                    else -1
                )
                s_mcf = (
                    _flat_slice_start(b_slices, "maj_cand_feat_u16")
                    if (is_v73 and _flat_slice_span(b_slices, "maj_cand_feat_u16") >= n_cf_s2)
                    else -1
                )
                s_me = _flat_slice_start(b_slices, "maj_ev_u32")
                s_md = _flat_slice_start(b_slices, "maj_desc_bk_i8")
                s_meta = _flat_slice_start(b_slices, "meta_i32")
                s_tail_pub = min(s_me, s_md, s_meta)
                vpub_bf16_end = (
                    max(s_mt + n_tok_s2, s_mext + n_ext_s2) if s_mext >= 0 else (s_mt + n_tok_s2)
                )
                can_split_pub = (
                    s_mt >= 0
                    and (s_mt + n_tok_s2) <= s_tail_pub
                    and (s_mext < 0 or (s_mext + n_ext_s2) <= s_tail_pub)
                    and (s_mcf < 0 or (s_mcf + n_cf_s2) <= s_tail_pub)
                    and s_tail_pub < total_pub_u32
                    and (s_me + b_sz * max_ev) <= total_pub_u32
                    and (s_md + (b_sz * 32 * 16) // 4) <= total_pub_u32
                    and (s_meta + 2 * b_sz) <= total_pub_u32
                )
                if can_split_pub:
                    pub_spec = _FlatPubSplitSpec(
                        b_loc=b_sz,
                        mt=s_mt,
                        mext_s=s_mext,
                        n_ext_u32=n_ext_s2,
                        mcf_s=s_mcf,
                        n_cf_u32=n_cf_s2,
                        me=s_me,
                        max_ev=max_ev,
                        md=s_md,
                        meta=s_meta,
                        s_tail=s_tail_pub,
                        total_words=total_pub_u32,
                        vpub_bf16_end=vpub_bf16_end,
                    )
                    s2_pub_split_specs[b_sz] = pub_spec

                    def _make_actor_split_b(spec: _FlatPubSplitSpec) -> Callable[..., Any]:
                        b_loc = spec.b_loc
                        ev_cols = spec.max_ev
                        mt_bf = spec.mt * 2
                        n_tok_bf = b_loc * 39 * 128
                        mext_bf = spec.mext_s * 2 if spec.mext_s >= 0 else -1
                        n_ext_bf = spec.n_ext_u32 * 2
                        mcf_bf = spec.mcf_s * 2 if spec.mcf_s >= 0 else -1
                        n_cf_bf = spec.n_cf_u32 * 2
                        me_rel = spec.me - spec.s_tail
                        md_rel = spec.md - spec.s_tail
                        meta_rel = spec.meta - spec.s_tail

                        @jax.jit
                        def _fn(
                            h_inf: Any,
                            ban_rii: jax.Array,
                            bf16_1d: jax.Array,
                            tail_u32: jax.Array,
                        ) -> jax.Array:
                            tok_bf = bf16_1d[mt_bf : mt_bf + n_tok_bf].reshape(b_loc, 39, 128)
                            ext_bf = (
                                bf16_1d[mext_bf : mext_bf + n_ext_bf].reshape(
                                    b_loc, 39, TOK_EXT_COLS_V73
                                )
                                if mext_bf >= 0
                                else None
                            )
                            cf_bf = (
                                bf16_1d[mcf_bf : mcf_bf + n_cf_bf].reshape(
                                    b_loc, 32, CAND_FEAT_COLS_V73
                                )
                                if mcf_bf >= 0
                                else None
                            )
                            ev_u = tail_u32[me_rel : me_rel + b_loc * ev_cols].reshape(
                                b_loc, ev_cols
                            )
                            db_i = lax.bitcast_convert_type(
                                tail_u32[md_rel : md_rel + (b_loc * 32 * 16) // 4], jnp.int8
                            ).reshape(b_loc, 32, 16)
                            meta_i = lax.bitcast_convert_type(
                                tail_u32[meta_rel : meta_rel + 2 * b_loc], jnp.int32
                            )
                            el_i = meta_i[0:b_loc]
                            lc_safe = jnp.maximum(meta_i[b_loc : 2 * b_loc], jnp.int32(1))
                            out = forward_model(
                                eval_infer_params_to_dict(h_inf),
                                s2_actor_cfg,
                                tok_bf,
                                tokens_ext_bf16=ext_bf,
                                events_u32=ev_u,
                                event_lens=el_i,
                                desc_bk=db_i,
                                cand_feat_bf16=cf_bf,
                                legal_counts=lc_safe,
                                return_dense_bk=True,
                                skip_value_head=True,
                                skip_belief_heads=True,
                                kernel_ops=rkops,
                            )
                            assert out.action_logits is not None
                            valid = jnp.arange(32, dtype=jnp.int32)[None, :] < lc_safe[:, None]
                            is_rii_a = (
                                db_i[:, :, _DESC_COL_KIND] == jnp.int8(_KIND_RIICHI_DISCARD)
                            ) | (db_i[:, :, _DESC_COL_DECLARE_RIICHI] > jnp.int8(0))
                            non_rii_ok = valid & (~is_rii_a)
                            apply_ban = ban_rii.astype(jnp.bool_) & jnp.any(non_rii_ok, axis=-1)
                            eff_valid = jnp.where(apply_ban[:, None], non_rii_ok, valid)
                            return jnp.argmax(
                                jnp.where(
                                    eff_valid,
                                    out.action_logits.astype(jnp.float32),
                                    jnp.float32(-1.0e30),
                                ),
                                axis=-1,
                            ).astype(jnp.int32)

                        return _fn

                    s2_actor_flat_jits[b_sz] = _make_actor_split_b(pub_spec)

                    if cfg.open_leaf_mode == "vpub_actor":

                        def _make_vpub_split_b(spec: _FlatPubSplitSpec) -> Callable[..., Any]:
                            b_loc = spec.b_loc
                            ev_cols = spec.max_ev
                            mt_bf = spec.mt * 2
                            n_tok_bf = b_loc * 39 * 128
                            mext_bf = spec.mext_s * 2 if spec.mext_s >= 0 else -1
                            n_ext_bf = spec.n_ext_u32 * 2

                            @jax.jit
                            def _fn(
                                vp_inf: Any,
                                vpub_bf16_1d: jax.Array,
                                ev_u32_1d: jax.Array,
                                el_i32_1d: jax.Array,
                            ) -> jax.Array:
                                tok_bf = vpub_bf16_1d[mt_bf : mt_bf + n_tok_bf].reshape(
                                    b_loc, 39, 128
                                )
                                ext_bf = (
                                    vpub_bf16_1d[mext_bf : mext_bf + n_ext_bf].reshape(
                                        b_loc, 39, TOK_EXT_COLS_V73
                                    )
                                    if mext_bf >= 0
                                    else None
                                )
                                ev_u = ev_u32_1d.reshape(b_loc, ev_cols)
                                out = forward_model(
                                    boot_val_infer_params_to_dict(vp_inf),
                                    vpub_cfg,
                                    tok_bf,
                                    tokens_ext_bf16=ext_bf,
                                    events_u32=ev_u,
                                    event_lens=el_i32_1d,
                                    skip_value_head=False,
                                    skip_belief_heads=True,
                                    kernel_ops=vpub_rkops,
                                )
                                assert out.rank4_logits is not None
                                rp = jax.nn.softmax(out.rank4_logits.astype(jnp.float32), axis=-1)
                                return jnp.einsum("nsr,r->ns", rp, u4_d)

                            return _fn

                        s2_vpub_flat_jits[b_sz] = _make_vpub_split_b(pub_spec)
                else:

                    def _make_actor_flat_b(
                        b_loc: int,
                        mt: int,
                        mext_s: int,
                        mcf_s: int,
                        me: int,
                        md: int,
                        meta: int,
                    ) -> Callable[..., Any]:
                        @jax.jit
                        def _fn(h_inf: Any, flat_u32: jax.Array, ban_rii: jax.Array) -> jax.Array:
                            tok_bf = lax.bitcast_convert_type(
                                flat_u32[mt : mt + (b_loc * 39 * 128) // 2], jnp.bfloat16
                            ).reshape(b_loc, 39, 128)
                            ext_bf = (
                                lax.bitcast_convert_type(
                                    flat_u32[
                                        mext_s : mext_s + (b_loc * 39 * TOK_EXT_COLS_V73) // 2
                                    ],
                                    jnp.bfloat16,
                                ).reshape(b_loc, 39, TOK_EXT_COLS_V73)
                                if mext_s >= 0
                                else None
                            )
                            cf_bf = (
                                lax.bitcast_convert_type(
                                    flat_u32[
                                        mcf_s : mcf_s + (b_loc * 32 * CAND_FEAT_COLS_V73) // 2
                                    ],
                                    jnp.bfloat16,
                                ).reshape(b_loc, 32, CAND_FEAT_COLS_V73)
                                if mcf_s >= 0
                                else None
                            )
                            ev_u = flat_u32[me : me + b_loc * max_ev].reshape(b_loc, max_ev)
                            db_i = lax.bitcast_convert_type(
                                flat_u32[md : md + (b_loc * 32 * 16) // 4], jnp.int8
                            ).reshape(b_loc, 32, 16)
                            meta_i = lax.bitcast_convert_type(
                                flat_u32[meta : meta + 2 * b_loc], jnp.int32
                            )
                            el_i = meta_i[0:b_loc]
                            lc_safe = jnp.maximum(meta_i[b_loc : 2 * b_loc], jnp.int32(1))
                            out = forward_model(
                                eval_infer_params_to_dict(h_inf),
                                s2_actor_cfg,
                                tok_bf,
                                tokens_ext_bf16=ext_bf,
                                events_u32=ev_u,
                                event_lens=el_i,
                                desc_bk=db_i,
                                cand_feat_bf16=cf_bf,
                                legal_counts=lc_safe,
                                return_dense_bk=True,
                                skip_value_head=True,
                                skip_belief_heads=True,
                                kernel_ops=rkops,
                            )
                            assert out.action_logits is not None
                            valid = jnp.arange(32, dtype=jnp.int32)[None, :] < lc_safe[:, None]
                            is_rii_a = (
                                db_i[:, :, _DESC_COL_KIND] == jnp.int8(_KIND_RIICHI_DISCARD)
                            ) | (db_i[:, :, _DESC_COL_DECLARE_RIICHI] > jnp.int8(0))
                            non_rii_ok = valid & (~is_rii_a)
                            apply_ban = ban_rii.astype(jnp.bool_) & jnp.any(non_rii_ok, axis=-1)
                            eff_valid = jnp.where(apply_ban[:, None], non_rii_ok, valid)
                            return jnp.argmax(
                                jnp.where(
                                    eff_valid,
                                    out.action_logits.astype(jnp.float32),
                                    jnp.float32(-1.0e30),
                                ),
                                axis=-1,
                            ).astype(jnp.int32)

                        return _fn

                    s2_actor_flat_jits[b_sz] = _make_actor_flat_b(
                        b_sz, s_mt, s_mext, s_mcf, s_me, s_md, s_meta
                    )

                    if cfg.open_leaf_mode == "vpub_actor":

                        def _make_vpub_flat_b(
                            b_loc: int, mt: int, mext_s: int, me: int, meta: int
                        ) -> Callable[..., Any]:
                            @jax.jit
                            def _fn(vp_inf: Any, flat_u32: jax.Array) -> jax.Array:
                                tok_bf = lax.bitcast_convert_type(
                                    flat_u32[mt : mt + (b_loc * 39 * 128) // 2], jnp.bfloat16
                                ).reshape(b_loc, 39, 128)
                                ext_bf = (
                                    lax.bitcast_convert_type(
                                        flat_u32[
                                            mext_s : mext_s + (b_loc * 39 * TOK_EXT_COLS_V73) // 2
                                        ],
                                        jnp.bfloat16,
                                    ).reshape(b_loc, 39, TOK_EXT_COLS_V73)
                                    if mext_s >= 0
                                    else None
                                )
                                ev_u = flat_u32[me : me + b_loc * max_ev].reshape(b_loc, max_ev)
                                el_i = lax.bitcast_convert_type(
                                    flat_u32[meta : meta + b_loc], jnp.int32
                                )
                                out = forward_model(
                                    boot_val_infer_params_to_dict(vp_inf),
                                    vpub_cfg,
                                    tok_bf,
                                    tokens_ext_bf16=ext_bf,
                                    events_u32=ev_u,
                                    event_lens=el_i,
                                    skip_value_head=False,
                                    skip_belief_heads=True,
                                    kernel_ops=vpub_rkops,
                                )
                                assert out.rank4_logits is not None
                                rp = jax.nn.softmax(out.rank4_logits.astype(jnp.float32), axis=-1)
                                return jnp.einsum("nsr,r->ns", rp, u4_d)

                            return _fn

                        s2_vpub_flat_jits[b_sz] = _make_vpub_flat_b(
                            b_sz, s_mt, s_mext, s_me, s_meta
                        )

        if fbs_fn is not None and need_privq_boot:
            for b_sz in s2_buckets:
                if b_sz < 16:
                    continue
                b_slices = _call_slices_fn(fbs_fn, b_sz, wire_version=wire_v)
                total_boot_u32 = int(b_slices["total_words"][1])
                s2_boot_flat_words[b_sz] = total_boot_u32
                s_tp = _flat_slice_start(b_slices, "tok_pub_u16")
                s_pe = _flat_slice_start(b_slices, "priv_extra_u16")
                n_tok_b = (b_sz * 39 * 128) // 2
                n_priv_b = (b_sz * 39 * 16) // 2
                n_ext_b = (b_sz * 39 * TOK_EXT_COLS_V73) // 2
                s_bext = (
                    _flat_slice_start(b_slices, "tok_ext_u16")
                    if (is_v73 and _flat_slice_span(b_slices, "tok_ext_u16") >= n_ext_b)
                    else -1
                )
                s_ev = _flat_slice_start(b_slices, "ev_u32")
                s_mt = _flat_slice_start(b_slices, "meta_i32")
                s_tail_boot = min(s_ev, s_mt)
                can_split_boot = (
                    s_tp >= 0
                    and (s_tp + n_tok_b) <= s_tail_boot
                    and s_pe >= 0
                    and (s_pe + n_priv_b) <= s_tail_boot
                    and (s_bext < 0 or (s_bext + n_ext_b) <= s_tail_boot)
                    and s_tail_boot < total_boot_u32
                    and (s_ev + b_sz * max_ev) <= total_boot_u32
                    and (s_mt + 2 * b_sz) <= total_boot_u32
                )
                if can_split_boot:
                    boot_spec = _FlatBootSplitSpec(
                        b_loc=b_sz,
                        tp=s_tp,
                        pe=s_pe,
                        bext_s=s_bext,
                        n_ext_u32=n_ext_b,
                        ev=s_ev,
                        max_ev=max_ev,
                        meta=s_mt,
                        s_tail=s_tail_boot,
                        total_words=total_boot_u32,
                    )
                    s2_boot_split_specs[b_sz] = boot_spec

                    def _make_boot_split_b(spec: _FlatBootSplitSpec) -> Callable[..., Any]:
                        b_loc = spec.b_loc
                        ev_cols = spec.max_ev
                        tp_bf = spec.tp * 2
                        n_tok_bf = b_loc * 39 * 128
                        pe_bf = spec.pe * 2
                        n_priv_bf = b_loc * 39 * 16
                        bext_bf = spec.bext_s * 2 if spec.bext_s >= 0 else -1
                        n_ext_bf = spec.n_ext_u32 * 2
                        ev_rel = spec.ev - spec.s_tail
                        meta_rel = spec.meta - spec.s_tail

                        @jax.jit
                        def _fn(qb_inf: Any, bf16_1d: jax.Array, tail_u32: jax.Array) -> jax.Array:
                            tok_bf = bf16_1d[tp_bf : tp_bf + n_tok_bf].reshape(b_loc, 39, 128)
                            priv_bf = bf16_1d[pe_bf : pe_bf + n_priv_bf].reshape(b_loc, 39, 16)
                            ext_bf = (
                                bf16_1d[bext_bf : bext_bf + n_ext_bf].reshape(
                                    b_loc, 39, TOK_EXT_COLS_V73
                                )
                                if bext_bf >= 0
                                else None
                            )
                            ev_u = tail_u32[ev_rel : ev_rel + b_loc * ev_cols].reshape(
                                b_loc, ev_cols
                            )
                            meta_i = lax.bitcast_convert_type(
                                tail_u32[meta_rel : meta_rel + 2 * b_loc], jnp.int32
                            )
                            el_i = meta_i[0:b_loc]
                            rh_i = meta_i[b_loc : 2 * b_loc]
                            out = forward_model(
                                boot_val_infer_params_to_dict(qb_inf),
                                privq_cfg,
                                tok_bf,
                                tokens_priv_extra_bf16=priv_bf,
                                tokens_ext_bf16=ext_bf,
                                events_u32=ev_u,
                                event_lens=el_i,
                                skip_belief_heads=True,
                                kernel_ops=privq_rkops,
                            )
                            assert out.rank4_logits is not None
                            rp = jax.nn.softmax(out.rank4_logits.astype(jnp.float32), axis=-1)
                            idx = jnp.arange(b_loc, dtype=jnp.int32)
                            return jnp.einsum("nr,r->n", rp[idx, rh_i & 3], u4_d)

                        return _fn

                    s2_boot_flat_jits[b_sz] = _make_boot_split_b(boot_spec)
                else:

                    def _make_boot_flat_b(
                        b_loc: int, tp: int, pe: int, bext_s: int, ev: int, meta: int
                    ) -> Callable[..., Any]:
                        @jax.jit
                        def _fn(qb_inf: Any, flat_u32: jax.Array) -> jax.Array:
                            tok_bf = lax.bitcast_convert_type(
                                flat_u32[tp : tp + (b_loc * 39 * 128) // 2], jnp.bfloat16
                            ).reshape(b_loc, 39, 128)
                            priv_bf = lax.bitcast_convert_type(
                                flat_u32[pe : pe + (b_loc * 39 * 16) // 2], jnp.bfloat16
                            ).reshape(b_loc, 39, 16)
                            ext_bf = (
                                lax.bitcast_convert_type(
                                    flat_u32[
                                        bext_s : bext_s + (b_loc * 39 * TOK_EXT_COLS_V73) // 2
                                    ],
                                    jnp.bfloat16,
                                ).reshape(b_loc, 39, TOK_EXT_COLS_V73)
                                if bext_s >= 0
                                else None
                            )
                            ev_u = flat_u32[ev : ev + b_loc * max_ev].reshape(b_loc, max_ev)
                            meta_i = lax.bitcast_convert_type(
                                flat_u32[meta : meta + 2 * b_loc], jnp.int32
                            )
                            el_i = meta_i[0:b_loc]
                            rh_i = meta_i[b_loc : 2 * b_loc]
                            out = forward_model(
                                boot_val_infer_params_to_dict(qb_inf),
                                privq_cfg,
                                tok_bf,
                                tokens_priv_extra_bf16=priv_bf,
                                tokens_ext_bf16=ext_bf,
                                events_u32=ev_u,
                                event_lens=el_i,
                                skip_belief_heads=True,
                                kernel_ops=privq_rkops,
                            )
                            assert out.rank4_logits is not None
                            rp = jax.nn.softmax(out.rank4_logits.astype(jnp.float32), axis=-1)
                            idx = jnp.arange(b_loc, dtype=jnp.int32)
                            return jnp.einsum("nr,r->n", rp[idx, rh_i & 3], u4_d)

                        return _fn

                    s2_boot_flat_jits[b_sz] = _make_boot_flat_b(
                        b_sz, s_tp, s_pe, s_bext, s_ev, s_mt
                    )

        adapter = NativeBeliefSearchAdapter(
            mext,
            pool_obj,
            sp_cpp,
            stage2_actor_fn=_s2_actor_jit,
            stage2_actor_flat_jits=s2_actor_flat_jits,
            stage2_boot_flat_jits=s2_boot_flat_jits,
            stage2_boot_fn=_s2_boot_jit if need_privq_boot else None,
            stage2_vpub_fn=_s2_vpub_jit if cfg.open_leaf_mode == "vpub_actor" else None,
            stage2_vpub_flat_jits=s2_vpub_flat_jits,
            stage2_pub_split_specs=s2_pub_split_specs,
            stage2_boot_split_specs=s2_boot_split_specs,
            vpub_params=vpub_boot,
            actor_params=s2_actor_inf,
            style_actor_params=style_infs,
            rollout_style_mode=cfg.rollout_style_mode,
            rollout_style_all_seats=bool(cfg.rollout_style_all_seats),
            privq_boot_params=privq_boot,
            payoff=u4_np,
            sharding=sh,
            s2_cap=s2_cap,
            s2_buckets=s2_buckets,
            seed=int(cfg.seed),
            bnet_sample_fn=bnet_sample_jit,
            bnet_params=bnet_params,
            infonce_score_fn=infonce_score_jit if use_infonce else None,
            infonce_params=infonce_params if use_infonce else None,
            k_prop=int(cfg.k_prop),
            infonce_temp=float(cfg.infonce_temp),
            infonce_unique_pps=bool(cfg.infonce_unique_pps),
            infonce_min_ess_frac=float(cfg.infonce_min_ess_frac),
            infonce_use_physics=ic_use_physics if use_infonce else False,
            vgrp_oracle=vgrp_mlp,
            open_leaf_mode=cfg.open_leaf_mode,
            oracle_belief=bool(cfg.oracle_belief),
            compact_active_lanes=bool(cfg.compact_active_lanes),
            is_cpu_platform=is_cpu,
        )
    else:
        vgrp_mlp = getattr(adapter, "vgrp_oracle", None)

    if not is_cpu:
        # Pre-warm every static-shape search JIT before eval wall-clock / XProf capture.
        oracle_s1_k1_wu = bool(cfg.oracle_belief) and (not skip_s1_eval)
        g_wave_wu = (
            min(int(cfg.wave_size), 128)
            if oracle_s1_k1_wu
            else max(1, int(cfg.wave_size) // k1_w_cfg)
        )
        s1_g_buckets_l = [g_wave_wu]
        if g_wave_wu > 32 and (32 * k1_s1_cfg) % 128 == 0:
            s1_g_buckets_l.append(32)
        elif 16 < g_wave_wu <= 32 and (16 * k1_s1_cfg) % 128 == 0:
            s1_g_buckets_l.append(16)
        s1_g_buckets = tuple(s1_g_buckets_l)
        s2_cap_wu = (
            adapter.s2_cap if isinstance(adapter, NativeBeliefSearchAdapter) else int(s2_cap)
        )
        gather_enc_jit_wu, gather_enc_b2w_jit, stage1_post_jit, stage2_post_jit = _get_search_jits()
        enc_wu_map: dict[int, tuple[Any, Any]] = {}
        for bi in ext_cfg.resolve_buckets(cfg.cohort_batch):
            w_raw_h: tuple[np.ndarray, ...] = (
                np.zeros((bi, 39, 128), dtype=np.uint16),
                np.zeros((bi, max_ev), dtype=np.uint32),
                np.zeros((bi,), dtype=np.int32),
                np.full((bi, 32, 16), -1, dtype=np.int8),
                np.ones((bi,), dtype=np.int32),
            )
            if is_v73:
                w_raw_h = w_raw_h + (
                    np.zeros((bi, 39, TOK_EXT_COLS_V73), dtype=np.uint16),
                    np.zeros((bi, 32, CAND_FEAT_COLS_V73), dtype=np.uint16),
                )
            w_args = jax.device_put(w_raw_h, sh)
            h_res = _hero_fwd_jit(hero_fwd_p, *w_args)
            if use_bnet and "encoded" in h_res and "b2_wait_logits" in h_res:
                for g_b in s1_g_buckets:
                    (wids_wu,) = jax.device_put((np.zeros((g_b,), dtype=np.int32),), sh)
                    e_b, b2_b = gather_enc_b2w_jit(
                        h_res["encoded"], h_res["b2_wait_logits"], wids_wu
                    )
                    jax.block_until_ready(e_b)
                    enc_wu_map[g_b] = (e_b, b2_b)
            elif use_infonce and "encoded" in h_res:
                for g_ic in tuple(dict.fromkeys((*_INFONCE_G_BUCKETS, g_wave_wu))):
                    (wids_wu,) = jax.device_put((np.zeros((g_ic,), dtype=np.int32),), sh)
                    jax.block_until_ready(gather_enc_jit_wu(h_res["encoded"], wids_wu))
            else:
                jax.block_until_ready(h_res["action_logits"])
        if use_infonce and infonce_score_jit is not None and infonce_params is not None:
            k_prop_ic = int(cfg.k_prop)
            for g_ic in _INFONCE_G_BUCKETS:
                if ic_use_physics:
                    e_ic_d, w_ic_d, p_ic_d = jax.device_put(
                        (
                            jnp.zeros((g_ic, 39, hero_cfg.width), dtype=jnp.bfloat16),
                            np.zeros((g_ic, k_prop_ic, 4, 37), dtype=np.uint8),
                            jnp.zeros((g_ic, k_prop_ic, 3, 4), dtype=jnp.uint32),
                        ),
                        sh,
                    )
                    jax.block_until_ready(infonce_score_jit(infonce_params, e_ic_d, w_ic_d, p_ic_d))
                else:
                    e_ic_d, w_ic_d = jax.device_put(
                        (
                            jnp.zeros((g_ic, 39, hero_cfg.width), dtype=jnp.bfloat16),
                            np.zeros((g_ic, k_prop_ic, 4, 37), dtype=np.uint8),
                        ),
                        sh,
                    )
                    jax.block_until_ready(infonce_score_jit(infonce_params, e_ic_d, w_ic_d))
        if use_bnet and bnet_sample_jit is not None and bnet_params is not None:
            for g_b in s1_g_buckets:
                if g_b not in enc_wu_map:
                    continue
                e_b, b2_b = enc_wu_map[g_b]
                rs_wu = np.tile(np.array([[13, 13, 13, 83]], dtype=np.int32), (g_b, 1))
                cs_wu = np.zeros((g_b, 37), dtype=np.int32)
                cs_wu[:, :30] = 4
                cs_wu[:, 30] = 2
                seed_wu, tok_bn_wu, rs_d_wu, cs_d_wu, rii_d_wu = jax.device_put(
                    (
                        np.uint32(0),
                        np.zeros((g_b, 39, 128), dtype=np.uint16),
                        rs_wu,
                        cs_wu,
                        np.zeros((g_b,), dtype=np.int32),
                    ),
                    sh,
                )
                jax.block_until_ready(
                    bnet_sample_jit(
                        bnet_params,
                        seed_wu,
                        e_b,
                        tok_bn_wu,
                        rs_d_wu,
                        cs_d_wu,
                        b2_b,
                        rii_d_wu,
                    )
                )
        if float(cfg.beta_mag) > 0.0 and eq_fwd_jit is not None and eq_inf is not None:
            for b_eq in _EQ_BUCKETS:
                eq_raw_wu: tuple[np.ndarray, ...] = (
                    np.zeros((b_eq, 39, 128), dtype=np.uint16),
                    np.zeros((b_eq, max_ev), dtype=np.uint32),
                    np.zeros((b_eq,), dtype=np.int32),
                    np.full((b_eq, 32, 16), -1, dtype=np.int8),
                    np.ones((b_eq,), dtype=np.int32),
                )
                if is_v73:
                    eq_raw_wu = eq_raw_wu + (
                        np.zeros((b_eq, 39, TOK_EXT_COLS_V73), dtype=np.uint16),
                        np.zeros((b_eq, 32, CAND_FEAT_COLS_V73), dtype=np.uint16),
                    )
                eq_in_b = jax.device_put(eq_raw_wu, sh)
                jax.block_until_ready(eq_fwd_jit(eq_inf, *eq_in_b))
        has_eq_wu = float(cfg.beta_mag) > 0.0 and (
            (eq_fwd_jit is not None and eq_inf is not None)
            or cfg.allow_self_eq
            or eq_ckpt_str.lower() == "self"
        )
        guard_wu_kw: dict[str, float] = {
            "guard_z_min": float(cfg.guard_z_min),
            "guard_min_pi": float(cfg.guard_min_pi),
            "guard_kan_min_pi": float(cfg.guard_kan_min_pi),
            "guard_kan_z_min": float(cfg.guard_kan_z_min),
            "guard_blueprint_veto_pi": float(cfg.guard_blueprint_veto_pi),
            "guard_blueprint_veto_z": float(cfg.guard_blueprint_veto_z),
        }
        sparta_wu_kw: dict[str, Any] = {
            "sparta_ev_mode": cfg.guard_mode == "sparta_ev",
            "sparta_dq_min": float(cfg.sparta_dq_min),
            "sparta_dq_min_tactical": float(cfg.sparta_dq_min_tactical),
            "sparta_z_min": float(cfg.sparta_z_min),
            "sparta_risky_di_dq_min": float(cfg.sparta_risky_di_dq_min),
            "sparta_risky_di_z_min": float(cfg.sparta_risky_di_z_min),
        }
        do_s2_wu = cfg.search_mode == "design_c_2stage" and int(cfg.rollout_depth) > 0
        oo_tau_wu = cfg.resolved_oorasu_tau()
        dedup_gate_wu = cfg.resolved_dedup_margin_gate()
        s1_in_main: Any = None
        q_wu_main: Any = None
        s1_dev_main: Any = None
        if not skip_s1_eval:
            assert stage1_fn is not None
            for g_b in s1_g_buckets:
                s1_raw_wu: tuple[np.ndarray, ...] = (
                    np.zeros((g_b, 39, 128), dtype=np.uint16),
                    np.zeros((g_b, max_ev), dtype=np.uint32),
                    np.zeros((g_b,), dtype=np.int32),
                    np.full((g_b, 32, 16), -1, dtype=np.int8),
                    np.ones((g_b,), dtype=np.int32),
                    np.zeros((g_b, k1_s1_cfg, 39, 16), dtype=np.uint16),
                    np.zeros((g_b, k1_s1_cfg), dtype=np.float32),
                    np.ones((g_b, k1_s1_cfg), dtype=np.uint8),
                    np.zeros((g_b, 32), dtype=np.float32),
                    np.zeros((g_b, 32), dtype=np.bool_),
                    np.zeros((g_b, 32), dtype=np.bool_),
                    np.zeros((g_b,), dtype=np.bool_),
                    np.zeros((g_b,), dtype=np.bool_),
                    np.zeros((g_b,), dtype=np.bool_),
                )
                if is_v73:
                    s1_raw_wu = s1_raw_wu + (
                        np.zeros((g_b, 39, TOK_EXT_COLS_V73), dtype=np.uint16),
                        np.zeros((g_b, 32, CAND_FEAT_COLS_V73), dtype=np.uint16),
                    )
                s1_in_b = jax.device_put(s1_raw_wu, sh)
                eq_lg_b = s1_in_b[8] if has_eq_wu else None
                if is_v73:
                    q_wu_b = stage1_fn(
                        privq_inf,
                        s1_in_b[0],
                        s1_in_b[1],
                        s1_in_b[2],
                        s1_in_b[3],
                        s1_in_b[4],
                        s1_in_b[5],
                        s1_in_b[14],
                        s1_in_b[15],
                    )
                else:
                    q_wu_b = stage1_fn(
                        privq_inf,
                        s1_in_b[0],
                        s1_in_b[1],
                        s1_in_b[2],
                        s1_in_b[3],
                        s1_in_b[4],
                        s1_in_b[5],
                    )
                if oracle_s1_k1_wu and k1_s1_cfg == 1:
                    q_post_wu = jnp.repeat(q_wu_b, 2, axis=1)
                    ll_post_wu = jnp.repeat(s1_in_b[6], 2, axis=1)
                    wv_post_wu = jnp.repeat(s1_in_b[7], 2, axis=1)
                else:
                    q_post_wu, ll_post_wu, wv_post_wu = q_wu_b, s1_in_b[6], s1_in_b[7]
                use_ht_s1_wu = (
                    bool(cfg.infonce_unique_pps)
                    and bool(use_infonce)
                    and (not bool(cfg.oracle_belief))
                    and (not bool(use_bnet))
                    and (int(cfg.k_prop) > k1_s1_cfg)
                )
                s1_host_b, s1_dev_b = stage1_post_jit(
                    q_post_wu,
                    ll_post_wu,
                    wv_post_wu,
                    s1_in_b[8],
                    eq_lg_b,
                    s1_in_b[4],
                    s1_in_b[3],
                    s1_in_b[9],
                    s1_in_b[10],
                    s1_in_b[11],
                    s1_in_b[12],
                    s1_in_b[13],
                    target_ess_ratio=float(cfg.target_ess_ratio),
                    bypass_ess_temper=use_ht_s1_wu,
                    tau=float(cfg.tau),
                    oorasu_tau=oo_tau_wu,
                    margin_delta=float(cfg.margin_delta),
                    dedup_margin_gate=dedup_gate_wu,
                    s1_disagree_z_min=float(cfg.s1_disagree_z_min),
                    beta_mag=float(cfg.beta_mag),
                    c_q=float(cfg.c_q),
                    sigma_epi=float(cfg.sigma_epi_s1),
                    welch_z0=float(cfg.welch_z0),
                    do_stage2_esc=do_s2_wu,
                    obscuro_k=int(cfg.obscuro_topk),
                    obscuro_min_p=float(cfg.obscuro_min_prob),
                    allow_self_eq=bool(cfg.allow_self_eq),
                    enable_safety_guard=bool(cfg.enable_safety_guard),
                    use_split_half_guard=bool(cfg.use_split_half_guard),
                    **sparta_wu_kw,
                    **guard_wu_kw,
                )
                jax.block_until_ready(s1_host_b)
                if g_b == g_wave_wu:
                    s1_in_main, q_wu_main, s1_dev_main = s1_in_b, q_wu_b, s1_dev_b
        if do_s2_wu:
            s2_buckets_wu = (
                adapter.s2_buckets
                if isinstance(adapter, NativeBeliefSearchAdapter)
                else _resolve_s2_buckets(s2_cap_wu)
            )
            a_flat_map = (
                adapter.stage2_actor_flat_jits
                if isinstance(adapter, NativeBeliefSearchAdapter)
                else {}
            )
            b_flat_map = (
                adapter.stage2_boot_flat_jits
                if isinstance(adapter, NativeBeliefSearchAdapter)
                else {}
            )
            vp_flat_map = (
                adapter.stage2_vpub_flat_jits
                if isinstance(adapter, NativeBeliefSearchAdapter)
                else {}
            )
            pub_split_map = (
                adapter._stage2_pub_split_specs
                if isinstance(adapter, NativeBeliefSearchAdapter)
                else {}
            )
            boot_split_map = (
                adapter._stage2_boot_split_specs
                if isinstance(adapter, NativeBeliefSearchAdapter)
                else {}
            )
            bf16_np_wu = np.dtype(jnp.bfloat16)
            warm_s2_boot = cfg.open_leaf_mode in ("privq", "privq_boot")
            warm_s2_vpub = cfg.open_leaf_mode == "vpub_actor"
            for b_wu in s2_buckets_wu:
                ban_wu = jax.device_put(np.zeros((b_wu,), dtype=np.bool_), sh)
                if isinstance(adapter, NativeBeliefSearchAdapter):
                    adapter._zeros_ban_dev[b_wu] = ban_wu
                afn = a_flat_map.get(b_wu)
                if afn is not None and s2_actor_flat_words.get(b_wu, 0) > 0:
                    zero_flat_a = np.zeros((s2_actor_flat_words[b_wu],), dtype=np.uint32)
                    if b_wu in pub_split_map:
                        dev_a_wu = jax.device_put(
                            _slice_flat_pub_actor_views(
                                zero_flat_a, pub_split_map[b_wu], bf16_np_wu
                            ),
                            sh,
                        )
                        jax.block_until_ready(afn(s2_actor_inf, ban_wu, *dev_a_wu))
                    else:
                        flat_wu = jax.device_put(zero_flat_a, sh)
                        jax.block_until_ready(afn(s2_actor_inf, flat_wu, ban_wu))
                else:
                    s2_a_raw: tuple[np.ndarray, ...] = (
                        np.zeros((b_wu, 39, 128), dtype=np.uint16),
                        np.zeros((b_wu, max_ev), dtype=np.uint32),
                        np.zeros((b_wu,), dtype=np.int32),
                        np.full((b_wu, 32, 16), -1, dtype=np.int8),
                        np.ones((b_wu,), dtype=np.int32),
                    )
                    if is_v73:
                        s2_a_in = jax.device_put(
                            s2_a_raw
                            + (
                                np.zeros((b_wu, 39, TOK_EXT_COLS_V73), dtype=np.uint16),
                                np.zeros((b_wu, 32, CAND_FEAT_COLS_V73), dtype=np.uint16),
                            ),
                            sh,
                        )
                        jax.block_until_ready(
                            _s2_actor_jit(
                                s2_actor_inf, *s2_a_in[:5], ban_wu, s2_a_in[5], s2_a_in[6]
                            )
                        )
                    else:
                        s2_a_in = jax.device_put(s2_a_raw, sh)
                        jax.block_until_ready(_s2_actor_jit(s2_actor_inf, *s2_a_in, ban_wu))
                if warm_s2_vpub and vpub_boot is not None:
                    vfn = vp_flat_map.get(b_wu)
                    if vfn is not None and s2_actor_flat_words.get(b_wu, 0) > 0:
                        zero_flat_vp = np.zeros((s2_actor_flat_words[b_wu],), dtype=np.uint32)
                        if b_wu in pub_split_map:
                            dev_vp_wu = jax.device_put(
                                _slice_flat_pub_vpub_views(
                                    zero_flat_vp, pub_split_map[b_wu], bf16_np_wu
                                ),
                                sh,
                            )
                            jax.block_until_ready(vfn(vpub_boot, *dev_vp_wu))
                        else:
                            flat_vp_wu = jax.device_put(zero_flat_vp, sh)
                            jax.block_until_ready(vfn(vpub_boot, flat_vp_wu))
                    else:
                        s2_vp_raw: tuple[np.ndarray, ...] = (
                            np.zeros((b_wu, 39, 128), dtype=np.uint16),
                            np.zeros((b_wu, max_ev), dtype=np.uint32),
                            np.zeros((b_wu,), dtype=np.int32),
                        )
                        if is_v73:
                            s2_vp_raw = s2_vp_raw + (
                                np.zeros((b_wu, 39, TOK_EXT_COLS_V73), dtype=np.uint16),
                            )
                        s2_vp_in = jax.device_put(s2_vp_raw, sh)
                        jax.block_until_ready(_s2_vpub_jit(vpub_boot, *s2_vp_in))
                if warm_s2_boot and privq_boot is not None:
                    bfn = b_flat_map.get(b_wu)
                    if bfn is not None and s2_boot_flat_words.get(b_wu, 0) > 0:
                        zero_flat_b = np.zeros((s2_boot_flat_words[b_wu],), dtype=np.uint32)
                        if b_wu in boot_split_map:
                            dev_b_wu = jax.device_put(
                                _slice_flat_boot_views(
                                    zero_flat_b, boot_split_map[b_wu], bf16_np_wu
                                ),
                                sh,
                            )
                            jax.block_until_ready(bfn(privq_boot, *dev_b_wu))
                        else:
                            flat_b_wu = jax.device_put(zero_flat_b, sh)
                            jax.block_until_ready(bfn(privq_boot, flat_b_wu))
                    else:
                        s2_b_raw: tuple[np.ndarray, ...] = (
                            np.zeros((b_wu, 39, 128), dtype=np.uint16),
                            np.zeros((b_wu, 39, 16), dtype=np.uint16),
                            np.zeros((b_wu, max_ev), dtype=np.uint32),
                            np.zeros((b_wu,), dtype=np.int32),
                            np.zeros((b_wu,), dtype=np.int32),
                        )
                        if is_v73:
                            s2_b_raw = s2_b_raw + (
                                np.zeros((b_wu, 39, TOK_EXT_COLS_V73), dtype=np.uint16),
                            )
                        s2_b_in = jax.device_put(s2_b_raw, sh)
                        jax.block_until_ready(_s2_boot_jit(privq_boot, *s2_b_in))
        if (not cfg.host_stage2_post) and (
            do_s2_wu or (cfg.enable_live_wall_le3_solver and int(cfg.lw_exact_max) >= 0)
        ):
            need_dealin_wu = do_s2_wu and (
                (bool(cfg.rao_blackwell_ply0_dealin) and k1_w_cfg > k2_w_cfg)
                or float(cfg.opd_defensive_anchor_frac) > 0.0
                or bool(cfg.enable_sashikomi_shortlist)
                or (
                    bool(cfg.enable_safety_guard)
                    and (float(cfg.di_guard_z_min) > 0.0 or cfg.guard_mode == "sparta_ev")
                )
            )
            mfmc_wu = 0.0 if (skip_s1_eval or bool(cfg.rao_blackwell_ply0_dealin)) else 0.90
            want_extra_wu = bool(str(cfg.dump_opd_shards_out or "").strip())
            if skip_s1_eval:
                lg_s2_wu, lc_s2_wu, desc_s2_wu, cb_s2_wu, ct_s2_wu, es_s2_wu, vf_s2_wu, tu_s2_wu = (
                    jax.device_put(
                        (
                            np.zeros((g_wave_wu, 32), dtype=np.float32),
                            np.ones((g_wave_wu,), dtype=np.int32),
                            np.full((g_wave_wu, 32, 16), -1, dtype=np.int8),
                            np.zeros((g_wave_wu, 32), dtype=np.bool_),
                            np.zeros((g_wave_wu, 32), dtype=np.bool_),
                            np.ones((g_wave_wu,), dtype=np.float32),
                            np.ones((g_wave_wu,), dtype=np.float32),
                            np.full((g_wave_wu,), float(cfg.tau), dtype=np.float32),
                        ),
                        sh,
                    )
                )
                eq_lg_wu = lg_s2_wu if has_eq_wu else None
                q_s2_wu = jax.device_put(np.zeros((g_wave_wu, k2_w_cfg, 32), dtype=np.float32), sh)
                wn_s2_wu = jax.device_put(
                    np.full((g_wave_wu, k2_w_cfg), 1.0 / float(k2_w_cfg), dtype=np.float32), sh
                )
            else:
                assert s1_in_main is not None and q_wu_main is not None and s1_dev_main is not None
                lg_s2_wu = s1_in_main[8]
                eq_lg_wu = s1_in_main[8] if has_eq_wu else None
                lc_s2_wu = s1_in_main[4]
                desc_s2_wu = s1_in_main[3]
                cb_s2_wu = s1_in_main[9]
                ct_s2_wu = s1_in_main[10]
                es_s2_wu = s1_dev_main[1]
                vf_s2_wu = s1_dev_main[2]
                tu_s2_wu = s1_dev_main[3]
                q_s2_wu = (
                    jnp.zeros((g_wave_wu, k2_w_cfg, 32), dtype=jnp.float32)
                    if oracle_s1_k1_wu
                    else q_wu_main
                )
                wn_s2_wu = (
                    jnp.full((g_wave_wu, k2_w_cfg), 1.0 / float(k2_w_cfg), dtype=jnp.float32)
                    if oracle_s1_k1_wu
                    else s1_dev_main[0]
                )
            s2_p_in = jax.device_put(
                (
                    np.arange(g_wave_wu, dtype=np.int32),
                    np.ones((g_wave_wu, 32), dtype=np.bool_),
                    np.zeros((g_wave_wu, k2_w_cfg, 32), dtype=np.float32),
                    np.zeros((g_wave_wu, k2_w_cfg, 32), dtype=np.bool_),
                    np.zeros((g_wave_wu, 32), dtype=np.float32) if need_dealin_wu else None,
                    np.zeros((g_wave_wu,), dtype=np.bool_) if need_dealin_wu else None,
                    np.zeros((g_wave_wu, 32), dtype=np.bool_),
                    np.zeros((g_wave_wu,), dtype=np.bool_),
                ),
                sh,
            )
            if do_s2_wu:
                jax.block_until_ready(
                    stage2_post_jit(
                        s2_p_in[0],
                        lg_s2_wu,
                        eq_lg_wu,
                        lc_s2_wu,
                        desc_s2_wu,
                        q_s2_wu,
                        wn_s2_wu,
                        es_s2_wu,
                        vf_s2_wu,
                        cb_s2_wu,
                        ct_s2_wu,
                        tu_s2_wu,
                        s2_p_in[1],
                        s2_p_in[2],
                        s2_p_in[3],
                        None,
                        None,
                        s2_p_in[4],
                        s2_p_in[5],
                        s2_p_in[6],
                        s2_p_in[7],
                        beta_mag=float(cfg.beta_mag),
                        c_q=float(cfg.c_q),
                        sigma_epi=float(cfg.sigma_epi_s2),
                        welch_z0=float(cfg.welch_z0),
                        obscuro_k=int(cfg.obscuro_topk),
                        obscuro_min_p=float(cfg.obscuro_min_prob),
                        stage2_rollout_blend=float(cfg.stage2_rollout_blend),
                        mfmc_gamma_max=mfmc_wu,
                        allow_self_eq=bool(cfg.allow_self_eq),
                        enable_safety_guard=bool(cfg.enable_safety_guard),
                        use_split_half_guard=bool(cfg.use_split_half_guard),
                        di_guard_delta=float(cfg.di_guard_delta),
                        di_guard_z_min=float(cfg.di_guard_z_min),
                        skip_stage1_privq=bool(skip_s1_eval),
                        return_extra=want_extra_wu,
                        **sparta_wu_kw,
                        **guard_wu_kw,
                    )
                )
            if cfg.enable_live_wall_le3_solver and int(cfg.lw_exact_max) >= 0:
                jax.block_until_ready(
                    stage2_post_jit(
                        s2_p_in[0],
                        lg_s2_wu,
                        eq_lg_wu,
                        lc_s2_wu,
                        desc_s2_wu,
                        q_s2_wu,
                        wn_s2_wu,
                        es_s2_wu,
                        vf_s2_wu,
                        cb_s2_wu,
                        ct_s2_wu,
                        tu_s2_wu,
                        s2_p_in[1],
                        s2_p_in[2],
                        s2_p_in[3],
                        None,
                        None,
                        s2_p_in[4],
                        s2_p_in[5],
                        None,
                        s2_p_in[7],
                        beta_mag=float(cfg.beta_mag),
                        c_q=float(cfg.c_q),
                        sigma_epi=0.005,
                        welch_z0=float(cfg.welch_z0),
                        obscuro_k=int(cfg.obscuro_topk),
                        obscuro_min_p=float(cfg.obscuro_min_prob),
                        stage2_rollout_blend=float(cfg.stage2_rollout_blend),
                        mfmc_gamma_max=0.0,
                        allow_self_eq=bool(cfg.allow_self_eq),
                        enable_safety_guard=bool(cfg.enable_safety_guard),
                        use_split_half_guard=bool(cfg.use_split_half_guard),
                        di_guard_delta=float(cfg.di_guard_delta),
                        di_guard_z_min=float(cfg.di_guard_z_min),
                        skip_stage1_privq=True,
                        return_extra=want_extra_wu,
                        **sparta_wu_kw,
                        **guard_wu_kw,
                    )
                )

    coord = DesignCSearchCoordinator(
        cfg,
        actor_forward_fn=_actor_fwd_wrapper,
        eq_forward_fn=eq_forward_wrapper,
        stage1_privq_fn=stage1_fn,
        privq_params=privq_inf,
        search_pool=adapter,
        vgrp_oracle=vgrp_mlp,
        sharding=sh,
    )
    replay_on = bool(str(cfg.dump_replays_out).strip()) and int(cfg.dump_replays_games) > 0
    coord.record_debug_meta = replay_on

    xprof_dir = str(cfg.profile_xprof_dir or "").strip()
    xprof_state = {"tick": 0, "active": False, "t0": time.monotonic()}

    def _hero_selector(cohort_idx: int, prep: dict[str, Any]) -> np.ndarray:
        xprof_state["tick"] += 1
        tick = xprof_state["tick"]
        if xprof_dir and tick == 14 and not xprof_state["active"]:
            jax.profiler.start_trace(xprof_dir)
            xprof_state["active"] = True
        n_hero = int(prep.get("n_hero", 0))
        if isinstance(adapter, NativeBeliefSearchAdapter):
            adapter.active_cohort = int(cohort_idx)
        lc_hero = np.array(prep["hero_legal_counts"], dtype=np.int32, copy=True)
        if n_hero < lc_hero.shape[0]:
            lc_hero[n_hero:] = 0
        chosen = coord.select_actions(
            np.asarray(prep["hero_tok_pad128_u16"]),
            np.asarray(prep["hero_events_u32"]),
            np.asarray(prep["hero_event_lens"], dtype=np.int32),
            np.asarray(prep["hero_desc_bk"]),
            lc_hero,
            game_indices=np.arange(int(lc_hero.shape[0]), dtype=np.int32),
            tok_ext_u16=(
                np.asarray(prep["hero_tok_ext_u16"]) if "hero_tok_ext_u16" in prep else None
            ),
            cand_feat_u16=(
                np.asarray(prep["hero_cand_feat_u16"]) if "hero_cand_feat_u16" in prep else None
            ),
        )
        if xprof_state["active"] and tick == 21:
            jax.profiler.stop_trace()
            xprof_state["active"] = False
        if tick == 1 or (tick % 50) == 0:
            t_el = max(time.monotonic() - float(xprof_state["t0"]), 1.0e-3)
            tel = coord.telemetry
            dec_n = max(int(tel.decision_turns), 1)
            hard_n = int(tel.hard_turns)
            s2_n = int(tel.stage2_turns)
            ov_n = int(tel.search_overrides)
            print(
                f"[eval-search-tpu] progress tick={tick} elapsed={t_el:.1f}s "
                f"dec={dec_n} hard={100.0 * hard_n / dec_n:.1f}% "
                f"s2={s2_n} ({100.0 * s2_n / dec_n:.1f}%) "
                f"ov={ov_n} ({100.0 * ov_n / max(hard_n, 1):.2f}% of hard) "
                f"ms/tick={1000.0 * t_el / tick:.1f}",
                flush=True,
            )
        return np.asarray(chosen[:n_hero], dtype=np.int32)

    try:
        raw_eval = evaluate_ext_tpu(
            ext_cfg,
            pool=pool_obj,
            device=dev,
            hero_params_override=hero_p_raw,
            hero_cfg_override=hero_ckpt_cfg,
            hero_action_selector=_hero_selector,
            replay_search_meta_fn=coord.pop_last_batch_debug if replay_on else None,
        )
    finally:
        coord.close()
        if xprof_state["active"]:
            jax.profiler.stop_trace()
            xprof_state["active"] = False

    summary = attach_search_telemetry(
        raw_eval,
        cfg,
        coord.telemetry,
        infonce_use_physics=ic_use_physics,
        cand_rec_loops=int(hero_cfg.rec_loops),
        s2_rollout_rec_loops=int(s2_actor_cfg.rec_loops),
    )
    if cfg.json_out:
        atomic_write_json(cfg.json_out, summary)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for Phase 4C Design-C mega-batched TPU search evaluation."""
    ap = argparse.ArgumentParser(description="Design-C 2-stage mega-batched TPU search evaluator.")
    ap.add_argument("--tables", "--assets-dir", dest="tables_dir", default="mahcu/assets")
    choices_map: dict[str, tuple[str, ...]] = {
        "search_mode": ("0ply", "stage1_privq", "design_c_2stage", "path_b"),
        "opp_type": ("mortal0308", "epsilon760", "hydra711", "v72"),
        "opp_prec": ("auto", "fp32", "tf32", "bf16"),
        "utility_mode": ("arena", "tenhou", "mean_rank", "chase1", "avoid4"),
        "kernel_backend": ("xla", "tier15", "tier2"),
        "guard_mode": ("welch_z", "sparta_ev"),
        "open_leaf_mode": ("privq", "privq_boot", "vgrp_only", "vpub_actor"),
        "rollout_style_mode": ("root", "world"),
    }
    for f in fields(SearchEvalConfig):
        if f.name == "tables_dir":
            continue
        flag, choices = f"--{f.name.replace('_', '-')}", choices_map.get(f.name)
        if f.name == "opd_defensive_anchor_frac":
            ap.add_argument(
                flag,
                "--defensive-anchor-frac",
                dest="opd_defensive_anchor_frac",
                type=float,
                default=f.default,
            )
        elif f.name == "dump_opd_shards_out":
            ap.add_argument(
                flag,
                "--opd-dump-dir",
                dest="dump_opd_shards_out",
                type=str,
                default=f.default,
            )
        elif f.name in ("cand_ckpt", "opp_type"):
            ap.add_argument(flag, required=True, **({"choices": choices} if choices else {}))
        elif f.name == "b2_logit_bias":
            ap.add_argument(
                flag,
                type=float,
                default=None,
                help=(
                    "Explicit B2 wait logit bias override (default: None => adopt InfoNCE "
                    "ic_meta['b2_logit_bias'], else -ln(hero_meta['b2_pos_weight']), else -ln(4.0))."
                ),
            )
        elif f.name == "opp_fp32":
            ap.add_argument(flag, action="store_true")
        elif isinstance(f.default, bool):
            ap.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
        elif choices is not None:
            ap.add_argument(flag, default=f.default, choices=choices)
        else:
            ap.add_argument(flag, type=type(f.default), default=f.default)
    ap.add_argument("--scoped-vmem-kib", type=int, default=98304)
    ap.add_argument("--clearml-log", action="store_true")
    ap.add_argument("--clearml-project", default="Hydra3/v7.2")
    ap.add_argument("--clearml-name", default="")
    ap.add_argument("--clearml-iter", type=int, default=0)
    ap.add_argument("--clearml-tags", default="v7.2,tpu,search,design_c,plackett_luce,aivat")
    return ap


def _print_search_summary(rec: dict[str, Any]) -> None:
    loop_extra = ""
    if (
        float(rec.get("loop_kl_mean", 0.0)) > 0.0
        or float(rec.get("loop_early_exit_rate", 0.0)) > 0.0
    ):
        loop_extra = (
            f" loop_kl={float(rec.get('loop_kl_mean', 0.0)):.4f}"
            f"(p90={float(rec.get('loop_kl_p90', 0.0)):.4f})"
            f" loop_ee={100.0 * float(rec.get('loop_early_exit_rate', 0.0)):.1f}%"
        )
    print(
        f"[eval-search-tpu] mode={rec.get('search_mode')} opp={rec.get('opp_type')} "
        f"games={rec.get('games_completed', 0)} PL120={float(rec.get('aivat_arena_pl120', 0.0)):+.2f}"
        f" +/- {float(rec.get('aivat_arena_pl120_se', 0.0)):.2f} | "
        f"hard={100.0 * float(rec.get('hard_turn_rate', 0.0)):.1f}% "
        f"tier1={100.0 * float(rec.get('tier1_resolve_rate', 1.0)):.1f}% "
        f"ov={100.0 * float(rec.get('search_override_rate', 0.0)):.1f}% "
        f"ess={float(rec.get('bayes_ess_ratio', 1.0)):.3f} "
        f"jensen={float(rec.get('jensen_gap', 0.0)):.4f} "
        f"riichi_inv={int(rec.get('riichi_invalid_worlds', 0))} "
        f"cert={int(rec.get('agari_cert_applied', 0))}{loop_extra}"
    )


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.clearml_log and not args.json_out:
        raise ValueError("--clearml-log requires --json-out <path>")

    cur = os.environ.get("LIBTPU_INIT_ARGS", "")
    if "xla_tpu_scoped_vmem_limit_kib" not in cur:
        os.environ["LIBTPU_INIT_ARGS"] = (
            f"{cur} --xla_tpu_scoped_vmem_limit_kib={int(args.scoped_vmem_kib)}".strip()
        )
    if os.environ.get("JAX_COMPILATION_CACHE_DIR"):
        for k, v in (
            ("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0"),
            ("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1"),
            ("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all"),
            ("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296"),
        ):
            os.environ.setdefault(k, v)

    pkg_root = str(Path(__file__).resolve().parents[1])
    if pkg_root not in sys.path:
        sys.path.insert(0, pkg_root)

    cfg = SearchEvalConfig.from_namespace(args)
    summary = evaluate_search_tpu(cfg)
    _print_search_summary(summary)
    if args.clearml_log:
        log_script = Path(__file__).resolve().parents[2] / "scripts" / "v72_clearml_eval_log.py"
        resolved_cand_arch = str(summary.get("cand_arch") or args.cand_arch)
        name = (
            args.clearml_name
            or f"tpu_search_{args.search_mode}_{resolved_cand_arch}_vs_{args.opp_type}_s{args.seed}"
        )
        cmd = [
            sys.executable,
            str(log_script),
            "--project",
            str(args.clearml_project),
            "--name",
            name,
            "--iter",
            str(int(args.clearml_iter)),
            "--tags",
            str(args.clearml_tags),
            str(args.json_out),
        ]
        subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
