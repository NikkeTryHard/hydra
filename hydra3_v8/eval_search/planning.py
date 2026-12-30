"""Search planning, padding, and host post-processing helper routines."""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from hydra3_v8.eval_search.constants import (
    _DEFAULT_SEARCH_POOL_MAX_THREADS,
    _INFONCE_G_BUCKETS,
)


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
