"""Pure-XLA Mega-Batch TPU v6e-1 Trainer for Wait-Conditioned 13-Step AR B-Net v7.3.

Trains B-Net v7.3 (~4.73M params) at B=2,048 mega-batches (~15-22 min for 180M states on v6e-1)
over live double-buffered MahCu rollouts from a frozen Actor (+ optional `--league-ckpts` diversity
and `--ood-eps 0.12` legal-action exploration), with periodic held-out Gate-2 validation probes
(`raw_riichi_tenpai_rate`, `b2_wait_ece`, `opp_shanten_emd`, `bnet_nll_per_tile`), atomic
safetensors checkpointing (full P1-25 `__metadata__`), and structured JSONL metrics logging.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import signal
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.bnet_tpu import (
    BNET_NOT_TENPAI,
    BNetV73Config,
    BNetV73TrainState,
    bnet_v73_loss,
    bnet_v73_sample_worlds,
    bnet_v73_train_step,
    bnet_v73_wait_log_probs,
    init_bnet_v73_train_state,
    load_bnet_v73_safetensors,
    sample_wait_targets_from_mask,
    save_bnet_v73_safetensors,
)
from hydra3_tpu.config import (
    WIRE_VERSION_V72,
    WIRE_VERSION_V73,
    V72ModelConfig,
    detect_tpu_kernel_config,
    infer_model_cfg_from_ckpt,
    supports_vertical_vmem_backbone,
)
from hydra3_tpu.kernels.dispatch import make_kernel_ops
from hydra3_tpu.model import ParamsDict, forward_model
from hydra3_tpu.rl_loss import sample_gumbel_actions_dense_bk, unpack_b2_bits
from hydra3_tpu.safetensors_io import count_params, get_git_sha, load_safetensors_params
from jax import lax
from safetensors import safe_open as st_safe_open

_ORPHAN_FACES: tuple[int, ...] = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)


@functools.lru_cache(maxsize=65536)
def _suit_dp_9(counts: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Exact minimum added tiles `(w0[0..4], w1[0..4])` for 0..4 melds + {0,1} pair in one suit."""
    # Pack (s_used, p_used, c1, c2) into a 10-bit int key to avoid tuple churn on cache misses.
    dp: dict[int, int] = {0: 0}
    for i in range(9):
        ci = counts[i]
        nxt: dict[int, int] = {}
        max_seq_cap = 4 if i <= 6 else 0
        for key, cost in dp.items():
            s_used = key >> 7
            p_used = (key >> 6) & 1
            c1 = (key >> 3) & 7
            c2 = key & 7
            max_ns = min(4 - s_used, 4 - c1, max_seq_cap)
            for ns in range(max_ns + 1):
                c1_ns = c1 + ns
                s_ns = s_used + ns
                c_next = ((c2 + ns) << 3) | ns
                ncost = cost + (c1_ns - ci if c1_ns > ci else 0)
                nkey = (s_ns << 7) | (p_used << 6) | c_next
                prev = nxt.get(nkey)
                if prev is None or ncost < prev:
                    nxt[nkey] = ncost
                if p_used == 0 and c1_ns <= 2:
                    req = c1_ns + 2
                    ncost = cost + (req - ci if req > ci else 0)
                    nkey = (s_ns << 7) | 64 | c_next
                    prev = nxt.get(nkey)
                    if prev is None or ncost < prev:
                        nxt[nkey] = ncost
                if s_ns < 4 and c1_ns <= 1:
                    req = c1_ns + 3
                    ncost = cost + (req - ci if req > ci else 0)
                    nkey = ((s_ns + 1) << 7) | (p_used << 6) | c_next
                    prev = nxt.get(nkey)
                    if prev is None or ncost < prev:
                        nxt[nkey] = ncost
        dp = nxt
    w0 = [99, 99, 99, 99, 99]
    w1 = [99, 99, 99, 99, 99]
    for key, cost in dp.items():
        if (key & 63) == 0:
            s_used = key >> 7
            if (key & 64) == 0:
                w0[s_used] = min(w0[s_used], cost)
            elif cost < w1[s_used]:
                w1[s_used] = cost
    return tuple(w0), tuple(w1)


@functools.lru_cache(maxsize=16384)
def _honors_dp_7(counts: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Exact minimum added tiles `(h0[0..4], h1[0..4])` for 0..4 triplets + {0,1} pair in honors."""
    h0 = [0, 99, 99, 99, 99]
    h1 = [99, 99, 99, 99, 99]
    for cf in counts:
        nt = 3 - cf if cf < 3 else 0
        npair = 2 - cf if cf < 2 else 0
        nh0 = list(h0)
        nh1 = list(h1)
        for s in range(5):
            if s < 4:
                nh0[s + 1] = min(nh0[s + 1], h0[s] + nt)
                nh1[s + 1] = min(nh1[s + 1], h1[s] + nt)
            nh1[s] = min(nh1[s], h0[s] + npair)
        h0, h1 = nh0, nh1
    return tuple(h0), tuple(h1)


def _merge_sh_dp(
    a0: tuple[int, ...], a1: tuple[int, ...], b0: tuple[int, ...], b1: tuple[int, ...]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    o0 = (
        a0[0] + b0[0],
        min(a0[1] + b0[0], a0[0] + b0[1]),
        min(a0[2] + b0[0], a0[1] + b0[1], a0[0] + b0[2]),
        min(a0[3] + b0[0], a0[2] + b0[1], a0[1] + b0[2], a0[0] + b0[3]),
        min(a0[4] + b0[0], a0[3] + b0[1], a0[2] + b0[2], a0[1] + b0[3], a0[0] + b0[4]),
    )
    o1 = (
        min(a1[0] + b0[0], a0[0] + b1[0]),
        min(a1[1] + b0[0], a0[1] + b1[0], a1[0] + b0[1], a0[0] + b1[1]),
        min(
            a1[2] + b0[0],
            a0[2] + b1[0],
            a1[1] + b0[1],
            a0[1] + b1[1],
            a1[0] + b0[2],
            a0[0] + b1[2],
        ),
        min(
            a1[3] + b0[0],
            a0[3] + b1[0],
            a1[2] + b0[1],
            a0[2] + b1[1],
            a1[1] + b0[2],
            a0[1] + b1[2],
            a1[0] + b0[3],
            a0[0] + b1[3],
        ),
        min(
            a1[4] + b0[0],
            a0[4] + b1[0],
            a1[3] + b0[1],
            a0[3] + b1[1],
            a1[2] + b0[2],
            a0[2] + b1[2],
            a1[1] + b0[3],
            a0[1] + b1[3],
            a1[0] + b0[4],
            a0[0] + b1[4],
        ),
    )
    return o0, o1


def compute_hand_shanten_34(counts_34: np.ndarray | list[int], meld_count: int = 0) -> int:
    """Exact Riichi Mahjong shanten (`-1`=agari, `0`=tenpai, `1..6`) for a 34-face count vector."""
    if isinstance(counts_34, np.ndarray):
        c: list[int] = counts_34.astype(np.int32, copy=False).tolist()
    elif isinstance(counts_34, list):
        c = counts_34
    else:
        c = [int(counts_34[i]) for i in range(34)]
    mc = max(0, min(4, int(meld_count)))
    t_sets = 4 - mc
    s0 = _suit_dp_9(tuple(c[0:9]))
    s1 = _suit_dp_9(tuple(c[9:18]))
    s2 = _suit_dp_9(tuple(c[18:27]))
    h0, h1 = _honors_dp_7(tuple(c[27:34]))
    m01_0, m01_1 = _merge_sh_dp(s0[0], s0[1], s1[0], s1[1])
    m23_0, m23_1 = _merge_sh_dp(s2[0], s2[1], h0, h1)
    best1 = 99
    for k in range(t_sets + 1):
        best1 = min(best1, m01_1[t_sets - k] + m23_0[k], m01_0[t_sets - k] + m23_1[k])
    best = best1 - 1
    if mc == 0:
        pairs = 0
        kinds = 0
        for x in c:
            if x > 0:
                kinds += 1
                if x >= 2:
                    pairs += 1
        sh_pairs = 6 - pairs + (7 - kinds if kinds < 7 else 0)
        o_kinds = 0
        o_pair = 0
        for f in _ORPHAN_FACES:
            cf = c[f]
            if cf > 0:
                o_kinds += 1
                if cf >= 2:
                    o_pair = 1
        best = min(best, sh_pairs, 13 - o_kinds - o_pair)
    return max(-1, min(6, int(best)))


def fold_world37_to_hand34(world_37: np.ndarray) -> np.ndarray:
    """Fold red-5 counts `34, 35, 36` into standard faces `4, 13, 22` -> `[..., 34]` int32."""
    w = np.asarray(world_37, dtype=np.int32)
    h34 = w[..., :34].copy()
    h34[..., 4] += w[..., 34]
    h34[..., 13] += w[..., 35]
    h34[..., 22] += w[..., 36]
    return h34


def _compute_ece(p_vals: np.ndarray, y_vals: np.ndarray, ece_bins: int) -> float:
    """Compute binned Expected Calibration Error over paired confidence/outcome arrays."""
    p_flat = np.asarray(p_vals, dtype=np.float64).reshape(-1)
    y_flat = np.asarray(y_vals, dtype=np.float64).reshape(-1)
    n_tot = int(p_flat.size)
    if n_tot == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, ece_bins + 1)
    ece = 0.0
    for bi in range(ece_bins):
        lo, hi = edges[bi], edges[bi + 1]
        in_bin = (p_flat >= lo) & (p_flat <= hi if bi == ece_bins - 1 else p_flat < hi)
        cnt = int(np.sum(in_bin))
        if cnt > 0:
            ece += (cnt / n_tot) * abs(
                float(np.mean(p_flat[in_bin])) - float(np.mean(y_flat[in_bin]))
            )
    return float(ece)


def compute_gate2_metrics(
    *,
    sampled_worlds_4x37: np.ndarray,
    target_counts_4x37: np.ndarray,
    wait_probs_3x35: np.ndarray,
    b2_wait_mask_3x34: np.ndarray,
    opp_riichi_3: np.ndarray,
    opp_meld_counts_3: np.ndarray | None = None,
    nll_per_tile: float = 0.0,
    ece_bins: int = 10,
) -> dict[str, float]:
    """Compute Gate-2 held-out belief audit metrics (`raw_riichi_tenpai_rate`, `b2_wait_ece`, `opp_shanten_emd`)."""
    B = int(sampled_worlds_4x37.shape[0])
    s_h34 = fold_world37_to_hand34(sampled_worlds_4x37[:, :3, :])
    t_h34 = fold_world37_to_hand34(target_counts_4x37[:, :3, :])
    rii = np.asarray(opp_riichi_3, dtype=np.bool_)
    mc_arr = (
        np.zeros((B, 3), dtype=np.int32)
        if opp_meld_counts_3 is None
        else np.asarray(opp_meld_counts_3, dtype=np.int32)
    )
    hist_s = np.zeros((7,), dtype=np.float64)
    hist_t = np.zeros((7,), dtype=np.float64)
    rii_total, rii_tenpai = 0, 0
    s_h34_l = s_h34.tolist()
    t_h34_l = t_h34.tolist()
    rii_l = rii.tolist()
    mc_l = mc_arr.tolist()
    for b in range(B):
        s_row = s_h34_l[b]
        t_row = t_h34_l[b]
        r_row = rii_l[b]
        m_row = mc_l[b]
        for z in range(3):
            mc = m_row[z]
            sh_s = compute_hand_shanten_34(s_row[z], mc)
            if sh_s < 0:
                sh_s = 0
            elif sh_s > 6:
                sh_s = 6
            sh_t = compute_hand_shanten_34(t_row[z], mc)
            if sh_t < 0:
                sh_t = 0
            elif sh_t > 6:
                sh_t = 6
            hist_s[sh_s] += 1.0
            hist_t[sh_t] += 1.0
            if r_row[z]:
                rii_total += 1
                if sh_s == 0:
                    rii_tenpai += 1

    raw_rii_tenpai = float(rii_tenpai / rii_total) if rii_total > 0 else float("nan")
    cdf_s = np.cumsum(hist_s / max(float(np.sum(hist_s)), 1.0))
    cdf_t = np.cumsum(hist_t / max(float(np.sum(hist_t)), 1.0))
    opp_shanten_emd = float(np.sum(np.abs(cdf_s - cdf_t)))

    # P1-11 FIX: evaluate ECE on top-1 predicted wait probability vs whether that face is an actual wait
    # (avoids irreducible single-label softmax vs multi-hot sum~2.2 calibration bias).
    # P1-07 FIX: also report `riichi_wait_ece` strictly over Riichi seats without noten dilution.
    wp_34 = np.clip(np.asarray(wait_probs_3x35[:, :, :34], dtype=np.float64), 0.0, 1.0)
    p_tenpai = np.clip(1.0 - np.asarray(wait_probs_3x35[:, :, 34], dtype=np.float64), 0.0, 1.0)
    top_f = np.argmax(wp_34, axis=-1)
    b_ar = np.arange(wp_34.shape[0])[:, None]
    z_ar = np.arange(wp_34.shape[1])[None, :]
    wp_top = wp_34[b_ar, z_ar, top_f]
    p_flat = np.concatenate([wp_top.reshape(-1), p_tenpai.reshape(-1)])
    y_hit = (np.asarray(b2_wait_mask_3x34, dtype=np.float64)[b_ar, z_ar, top_f] > 0.5).astype(
        np.float64
    )
    y_tenpai = (np.sum(np.asarray(b2_wait_mask_3x34, dtype=np.float64) > 0.5, axis=-1) > 0).astype(
        np.float64
    )
    y_flat = np.concatenate([y_hit.reshape(-1), y_tenpai.reshape(-1)])
    ece = _compute_ece(p_flat, y_flat, ece_bins)
    riichi_wait_ece = (
        _compute_ece(wp_top[rii], y_hit[rii], ece_bins) if bool(np.any(rii)) else float("nan")
    )

    row_err = int(np.max(np.abs(sampled_worlds_4x37.sum(axis=2) - target_counts_4x37.sum(axis=2))))
    col_err = int(np.max(np.abs(sampled_worlds_4x37.sum(axis=1) - target_counts_4x37.sum(axis=1))))
    return {
        "raw_riichi_tenpai_rate": raw_rii_tenpai,
        "b2_wait_ece": ece,
        "riichi_wait_ece": riichi_wait_ece,
        "opp_shanten_emd": opp_shanten_emd,
        "bnet_nll_per_tile": float(nll_per_tile),
        "riichi_seats_evaluated": float(rii_total),
        "max_row_err": float(row_err),
        "max_col_err": float(col_err),
    }


_PUB_TILE_COLS: tuple[int, ...] = (28, 34, 40, 96, 97, 98, 12)
_PUB_ZONE_COLS: tuple[int, ...] = (94, 93)


def _make_col_selector_np(k_dim: int, cols: tuple[int, ...]) -> np.ndarray:
    """Build exact `{0, 1}` `[k_dim, len(cols)]` selector matrix for single-pass BF16 MXU gather."""
    mat = np.zeros((k_dim, len(cols)), dtype=np.float32)
    for j, c in enumerate(cols):
        mat[c, j] = 1.0
    return mat


_PUB_TILE_SEL_128X7_NP: np.ndarray = _make_col_selector_np(128, _PUB_TILE_COLS)
_PUB_ZONE_SEL_128X2_NP: np.ndarray = _make_col_selector_np(128, _PUB_ZONE_COLS)


def extract_bnet_public_masks(
    tok_pub_bf16: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Extract `(opp_riichi [B,3], genbutsu [B,3,34], exhausted [B,34], opp_melds [B,3])` from v7.2 wire."""
    tok_bf = tok_pub_bf16.astype(jnp.bfloat16)
    k_dim = int(tok_bf.shape[-1])
    if k_dim == 128:
        s_tile_np = _PUB_TILE_SEL_128X7_NP
        s_zone_np = _PUB_ZONE_SEL_128X2_NP
    else:
        s_tile_np = _make_col_selector_np(k_dim, _PUB_TILE_COLS)
        s_zone_np = _make_col_selector_np(k_dim, _PUB_ZONE_COLS)

    # Select only needed columns via BF16 MXU (avoids 81.8 MB f32 cast + minor-dim=1 T(8,128) bloat)
    # and run boolean ops in B-minor `[..., B]` layout (cancels transpose inside `bnet_tpu`).
    sel_t = lax.dot_general(
        tok_bf[:, 0:34, :],
        jnp.asarray(s_tile_np, dtype=jnp.bfloat16),
        dimension_numbers=(((2,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    sel_t_bm = jnp.transpose(sel_t.astype(jnp.bfloat16), (2, 1, 0))
    t_hi = sel_t_bm > jnp.bfloat16(0.5)
    gb_bm = t_hi[0:3] | t_hi[3:6]
    genbutsu = jnp.transpose(gb_bm, (2, 0, 1))
    exhausted = jnp.transpose(t_hi[6], (1, 0))

    sel_z = lax.dot_general(
        tok_bf[:, 35:38, :],
        jnp.asarray(s_zone_np, dtype=jnp.bfloat16),
        dimension_numbers=(((2,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    sel_z_bm = jnp.transpose(sel_z, (2, 1, 0))
    opp_riichi = jnp.transpose(sel_z_bm[0] > jnp.float32(0.5), (1, 0))
    opp_melds = jnp.transpose(jnp.rint(sel_z_bm[1] * jnp.float32(4.0)).astype(jnp.int32), (1, 0))
    return opp_riichi, genbutsu, exhausted, opp_melds


def cosine_lr_schedule(
    step: int, *, total_steps: int, warmup_steps: int, peak_lr: float, min_lr: float
) -> float:
    """Linear warmup followed by cosine decay down to `min_lr`."""
    if 0 < step <= warmup_steps:
        return float(peak_lr) * (float(step) / float(warmup_steps))
    denom = max(1, int(total_steps) - int(warmup_steps))
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return float(min_lr) + 0.5 * (float(peak_lr) - float(min_lr)) * (1.0 + math.cos(math.pi * prog))


def _cosine_lr_jax(
    step_i: jax.Array,
    *,
    total_steps: int,
    warmup_steps: int,
    peak_lr: float,
    min_lr: float,
) -> jax.Array:
    """In-JIT linear warmup + cosine decay matching `cosine_lr_schedule` for `step_i >= 1`."""
    step_f = step_i.astype(jnp.float32)
    in_warm = (step_i > jnp.int32(0)) & (step_i <= jnp.int32(warmup_steps))
    lr_warm = jnp.float32(peak_lr) * (step_f / jnp.float32(max(1, int(warmup_steps))))
    denom = jnp.float32(max(1, int(total_steps) - int(warmup_steps)))
    prog = jnp.clip(
        (step_f - jnp.float32(warmup_steps)) / denom, jnp.float32(0.0), jnp.float32(1.0)
    )
    lr_cos = jnp.float32(min_lr) + jnp.float32(0.5 * (peak_lr - min_lr)) * (
        jnp.float32(1.0) + jnp.cos(jnp.float32(math.pi) * prog)
    )
    return jnp.where(in_warm, lr_warm, lr_cos)


def _prefetch_d2h(arr: jax.Array) -> None:
    """Initiate non-blocking async D2H DMA immediately after TPU kernel enqueue."""
    fn = getattr(arr, "copy_to_host_async", None)
    if fn is not None:
        fn()


def _put_stage_tuple(
    raw: tuple[np.ndarray, ...],
    sharding: jax.sharding.SingleDeviceSharding,
    *,
    is_cpu: bool,
) -> tuple[jax.Array, ...]:
    """Single batched H2D staging transfer (copies on CPU so C++ pool slabs never alias)."""
    if is_cpu:
        return jax.device_put(tuple(np.array(x, copy=True) for x in raw), sharding)
    return jax.device_put(raw, sharding)


def _make_actor_packer(actor_cfg: V72ModelConfig, kernel_ops: dict[str, Any]) -> Any | None:
    """Build reusable `rollout_mega_6l.pack_weights` JIT when Tier-1.5/2 rollout is active."""
    mega = kernel_ops.get("rollout_mega_6l")
    can_pack = (
        mega is not None
        and hasattr(mega, "pack_weights")
        and supports_vertical_vmem_backbone(actor_cfg)
        and actor_cfg.enable_graph_bias
    )
    if not can_pack:
        return None
    return jax.jit(lambda p: mega.pack_weights(p, actor_cfg))


def _pack_actor_on_device(
    params: ParamsDict,
    pack_fn: Any | None,
    sharding: jax.sharding.SingleDeviceSharding,
) -> ParamsDict:
    """Place Actor parameters on device and pre-pack `_stacked_rollout_w` once at startup."""
    p_dev: ParamsDict = jax.device_put(params, sharding)
    if pack_fn is None:
        return p_dev
    packed = jax.device_put(pack_fn(p_dev), sharding)
    return {**p_dev, "_stacked_rollout_w": packed}


def _place_train_state(
    state: BNetV73TrainState, sharding: jax.sharding.SingleDeviceSharding
) -> BNetV73TrainState:
    """Place B-Net training state on device with un-aliased leaves safe for `donate_argnums`."""

    def _fresh(d: ParamsDict) -> ParamsDict:
        return {k: jax.device_put(jnp.array(v, copy=True), sharding) for k, v in d.items()}

    return BNetV73TrainState(
        params=_fresh(state.params),
        ema_params=_fresh(state.ema_params),
        adam_m=_fresh(state.adam_m),
        adam_v=_fresh(state.adam_v),
        step=jax.device_put(jnp.array(state.step, copy=True), sharding),
    )


def _as_bf16_opt(arr: jax.Array | None) -> jax.Array | None:
    if arr is None:
        return None
    return (
        lax.bitcast_convert_type(arr, jnp.bfloat16)
        if arr.dtype == jnp.uint16
        else arr.astype(jnp.bfloat16)
    )


def _make_tpu_pool(
    mext: Any,
    tables_dir: str,
    *,
    batch_per_cohort: int,
    num_cohorts: int,
    num_threads: int,
    seed: int,
    wire_version: int = WIRE_VERSION_V72,
) -> Any:
    if int(wire_version) >= WIRE_VERSION_V73:
        return mext.MahCuTpuPool(
            str(tables_dir),
            batch_per_cohort=int(batch_per_cohort),
            num_cohorts=int(num_cohorts),
            num_threads=int(num_threads),
            seed=int(seed),
            rank=0,
            tc_mult=16,
            wire_version=int(wire_version),
        )
    return mext.MahCuTpuPool(
        str(tables_dir),
        int(batch_per_cohort),
        int(num_cohorts),
        int(num_threads),
        int(seed),
        0,
        16,
    )


def _build_stage_tuples(
    views: list[dict[str, Any]],
    *,
    is_v73: bool = False,
) -> tuple[list[tuple[np.ndarray, ...]], list[np.ndarray]]:
    """Pre-slice fixed-address cohort NumPy views once so ticks stage with 1 `device_put`."""
    stage_tuples: list[tuple[np.ndarray, ...]] = []
    aid_bk_views: list[np.ndarray] = []
    for v in views:
        base_t: tuple[np.ndarray, ...] = (
            v["tok_pub_u16"],
            v["events_u32"],
            v["event_lens"],
            v["desc_bk"],
            v["legal_counts"],
            v["b1_cd1_u8"],
            v["b2_wait_u64"].view(np.uint32).reshape(-1, 3, 2),
        )
        if is_v73:
            base_t = (*base_t, v["tok_ext_u16"], v["cand_feat_u16"])
        stage_tuples.append(base_t)
        aid_bk_views.append(v["cand_action_id_bk"])
    return stage_tuples, aid_bk_views


def _append_jsonl(path: Path, record: dict[str, Any], *, fsync: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
        f.flush()
        if fsync:
            os.fsync(f.fileno())


def _import_mahcu_tpu_ext() -> Any:
    try:
        import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Compiled `_mahcu_tpu_ext` is required for live rollouts (`pixi run test-tpu-host`)."
        ) from exc
    return mext


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Pure-XLA mega-batch TPU v6e-1 trainer for Wait-Conditioned 13-Step AR B-Net v7.3."
    )
    ap.add_argument("--actor-ckpt", required=True, help="Frozen deployment Actor safetensors ckpt.")
    ap.add_argument(
        "--actor-arch",
        default="auto",
        help="Actor V72ModelConfig preset or 'auto' to infer from checkpoint (default: auto).",
    )
    ap.add_argument(
        "--league-ckpts",
        default="",
        help="Optional comma-separated Actor checkpoints for rollout style diversity.",
    )
    ap.add_argument(
        "--ood-eps",
        type=float,
        default=0.12,
        help="Probability of uniform random legal action per decision during rollout (default: 0.12).",
    )
    ap.add_argument("--tables", "--tables-dir", dest="tables_dir", default="mahcu/assets")
    ap.add_argument(
        "--out-dir", required=True, help="Output directory for checkpoints and metrics.jsonl."
    )
    ap.add_argument(
        "--resume-ckpt", default="", help="Optional B-Net v7.3 safetensors to warm-start."
    )
    ap.add_argument("--batch-size", type=int, default=2048, help="Mega-batch size (default: 2048).")
    ap.add_argument(
        "--cohort-batch",
        type=int,
        default=512,
        help="Games per ping-pong cohort (default: 512; 1024 for 2-tick B=2048).",
    )
    ap.add_argument("--num-cohorts", type=int, default=2, help="Ping-pong cohorts (default: 2).")
    ap.add_argument("--num-threads", type=int, default=0, help="Host C++ worker threads (0=auto).")
    ap.add_argument(
        "--total-states", type=int, default=180_000_000, help="Total training states (180M)."
    )
    ap.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Optional hard step cap (>0 overrides total-states).",
    )
    ap.add_argument("--lr", type=float, default=6.0e-4)
    ap.add_argument("--min-lr", type=float, default=6.0e-5)
    ap.add_argument("--warmup-steps", type=int, default=1000)
    ap.add_argument("--weight-decay", type=float, default=1.0e-2)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--cond-dropout", type=float, default=0.20)
    ap.add_argument("--lambda-wait", type=float, default=0.25)
    ap.add_argument("--riichi-loss-weight", type=float, default=2.0)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-layers", type=int, default=3)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--ffn-dim", type=int, default=768)
    ap.add_argument("--sf-rank", type=int, default=16)
    ap.add_argument("--rollout-temp", type=float, default=1.0)
    ap.add_argument(
        "--val-every", type=int, default=1000, help="Gate-2 validation cadence in steps."
    )
    ap.add_argument("--val-states", type=int, default=2048, help="Held-out validation states.")
    ap.add_argument("--val-seed", type=int, default=81000, help="Held-out validation pool seed.")
    ap.add_argument(
        "--save-every", type=int, default=2000, help="Periodic checkpoint cadence in steps."
    )
    ap.add_argument("--log-every", type=int, default=50, help="Metrics log cadence in steps.")
    ap.add_argument("--seed", type=int, default=73000)
    ap.add_argument("--kernel-backend", default="tier2", choices=("xla", "tier15", "tier2"))
    ap.add_argument(
        "--profile-xprof-dir",
        default="",
        help="Optional XProf trace directory (traces steps 10..28 for TPU SOL audit).",
    )
    return ap


PendingCh = tuple[int, jax.Array, np.ndarray]
PendingAux = tuple[int, int, float, dict[str, jax.Array], float]


def _unpack_encoded_b39(enc: jax.Array, b_sz: int) -> jax.Array:
    """Unpack 3-game tiled `enc_sb [n_sb, 128, W]` into `[b_sz, 39, W]` in 1 fused pass."""
    if enc.shape[1] != 39:
        n_use = (b_sz + 2) // 3
        e = enc[:n_use]
        out = jnp.stack([e[:, 0:39, :], e[:, 39:78, :], e[:, 78:117, :]], axis=1).reshape(
            n_use * 3, 39, enc.shape[-1]
        )
        return out if n_use * 3 == b_sz else out[:b_sz]
    return enc


def _concat_ticks(xs: tuple[jax.Array, ...]) -> jax.Array:
    """Concatenate per-tick device tensors along batch axis (zero-op when `ticks_per_step == 1`)."""
    return xs[0] if len(xs) == 1 else jnp.concatenate(xs, axis=0)


def _sample_rollout_action_with_ood(
    action_logits: jax.Array,
    legal_counts: jax.Array,
    rng_key: jax.Array,
    *,
    ood_eps: float,
    rollout_temp: float,
    apply_ood: bool,
) -> tuple[jax.Array, jax.Array]:
    if apply_ood and ood_eps > 0.0:
        next_key, k_act, k_eps, k_uni = jax.random.split(rng_key, 4)
        ch_pol, _, _, _ = sample_gumbel_actions_dense_bk(
            k_act, action_logits, None, legal_counts, temperature=rollout_temp
        )
        lc = jnp.maximum(legal_counts.astype(jnp.int32), 1)
        ch_rand = jnp.floor(
            jax.random.uniform(k_uni, shape=lc.shape, dtype=jnp.float32) * lc.astype(jnp.float32)
        ).astype(jnp.int32)
        ch_rand = jnp.minimum(ch_rand, lc - 1)
        do_ood = jax.random.bernoulli(k_eps, p=float(ood_eps), shape=lc.shape)
        return jnp.where(do_ood, ch_rand, ch_pol), next_key
    next_key, k_act = jax.random.split(rng_key, 2)
    ch_pol, _, _, _ = sample_gumbel_actions_dense_bk(
        k_act, action_logits, None, legal_counts, temperature=rollout_temp
    )
    return ch_pol, next_key


def _make_beh_rollout_fn(
    beh_cfg: V72ModelConfig,
    beh_ops: dict[str, Any],
    *,
    ood_eps: float,
    rollout_temp: float,
) -> Any:
    """Compile a behavior-policy rollout tick JIT specialized to a league opponent's `V72ModelConfig`."""
    beh_is_v73 = int(beh_cfg.wire_version) >= WIRE_VERSION_V73
    beh_max_ev = int(beh_cfg.max_events)

    @functools.partial(jax.jit, static_argnames=("apply_ood",))
    def rollout_beh_tick_fn(
        behavior_actor_params: ParamsDict,
        tok_u16: jax.Array,
        ev_u32: jax.Array,
        ev_len: jax.Array,
        desc_bk: jax.Array,
        legal_counts: jax.Array,
        rng_key: jax.Array,
        tok_ext_u16: jax.Array | None = None,
        cand_feat_u16: jax.Array | None = None,
        *,
        apply_ood: bool = False,
    ) -> tuple[jax.Array, jax.Array]:
        tok_bf = lax.bitcast_convert_type(tok_u16, jnp.bfloat16)
        ev_use = ev_u32[:, :beh_max_ev]
        el_use = jnp.minimum(ev_len, jnp.int32(beh_max_ev))
        out_beh = forward_model(
            behavior_actor_params,
            beh_cfg,
            tok_bf,
            tokens_ext_bf16=(_as_bf16_opt(tok_ext_u16) if beh_is_v73 else None),
            events_u32=ev_use,
            event_lens=el_use,
            desc_bk=desc_bk,
            cand_feat_bf16=(_as_bf16_opt(cand_feat_u16) if beh_is_v73 else None),
            legal_counts=legal_counts,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops=beh_ops,
        )
        assert out_beh.action_logits is not None
        return _sample_rollout_action_with_ood(
            out_beh.action_logits,
            legal_counts,
            rng_key,
            ood_eps=ood_eps,
            rollout_temp=rollout_temp,
            apply_ood=apply_ood,
        )

    return rollout_beh_tick_fn


def _make_rollout_and_eval_fns(
    actor_cfg: V72ModelConfig,
    bnet_cfg: BNetV73Config,
    kernel_ops: dict[str, Any],
    *,
    ood_eps: float,
    rollout_temp: float,
    total_steps: int,
    warmup_steps: int,
    peak_lr: float,
    min_lr: float,
    weight_decay: float,
    grad_clip: float,
    ema_decay: float,
    donate_state: bool = False,
) -> tuple[Any, Any, Any, Any, Any]:
    """Compile JIT functions for Actor rollout, fused mega-batch B-Net training, and Gate-2 eval."""
    donate_kw: dict[str, Any] = {"donate_argnums": (0,)} if donate_state else {}
    actor_is_v73 = int(actor_cfg.wire_version) >= WIRE_VERSION_V73
    actor_max_ev = int(actor_cfg.max_events)

    def _sample_rollout_action(
        action_logits: jax.Array,
        legal_counts: jax.Array,
        rng_key: jax.Array,
        *,
        apply_ood: bool,
    ) -> tuple[jax.Array, jax.Array]:
        return _sample_rollout_action_with_ood(
            action_logits,
            legal_counts,
            rng_key,
            ood_eps=ood_eps,
            rollout_temp=rollout_temp,
            apply_ood=apply_ood,
        )

    def _run_bnet_train_core(
        state: BNetV73TrainState,
        enc_final: jax.Array,
        b2_wait_logits: jax.Array,
        tok_u16: jax.Array,
        b1_u8: jax.Array,
        b2_wait_u32: jax.Array,
        rng_key: jax.Array,
    ) -> tuple[BNetV73TrainState, dict[str, jax.Array], jax.Array]:
        next_key, k_w, k_drop = jax.random.split(rng_key, 3)
        lr = _cosine_lr_jax(
            state.step + jnp.int32(1),
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            peak_lr=peak_lr,
            min_lr=min_lr,
        )
        tok_bf = lax.bitcast_convert_type(tok_u16, jnp.bfloat16)
        opp_rii, gb, ex, _ = extract_bnet_public_masks(tok_bf)
        tgt_4x37 = b1_u8.astype(jnp.int32)
        row_s = jnp.sum(tgt_4x37, axis=-1)
        col_s = jnp.sum(tgt_4x37, axis=-2)
        b2_mask = unpack_b2_bits(b2_wait_u32)
        wait_tgt = sample_wait_targets_from_mask(k_w, b2_mask, col_sums_37=col_s)
        new_state, aux = bnet_v73_train_step(
            state,
            bnet_cfg,
            enc_final=enc_final,
            target_counts_4x37=tgt_4x37,
            wait_targets=wait_tgt,
            row_sums=row_s,
            col_sums=col_s,
            rng_key=k_drop,
            b2_wait_logits=b2_wait_logits,
            opp_riichi=opp_rii,
            genbutsu_mask=gb,
            exhausted_mask=ex,
            lr=lr,
            weight_decay=weight_decay,
            grad_clip=grad_clip,
            ema_decay=ema_decay,
        )
        return new_state, {**aux, "lr": lr}, next_key

    @functools.partial(jax.jit, static_argnames=("apply_ood",))
    def rollout_same_tick_fn(
        target_actor_params: ParamsDict,
        tok_u16: jax.Array,
        ev_u32: jax.Array,
        ev_len: jax.Array,
        desc_bk: jax.Array,
        legal_counts: jax.Array,
        rng_key: jax.Array,
        tok_ext_u16: jax.Array | None = None,
        cand_feat_u16: jax.Array | None = None,
        *,
        apply_ood: bool = False,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        tok_bf = lax.bitcast_convert_type(tok_u16, jnp.bfloat16)
        b_sz = tok_bf.shape[0]
        ev_use = ev_u32[:, :actor_max_ev]
        el_use = jnp.minimum(ev_len, jnp.int32(actor_max_ev))
        out_tgt = forward_model(
            target_actor_params,
            actor_cfg,
            tok_bf,
            tokens_ext_bf16=(_as_bf16_opt(tok_ext_u16) if actor_is_v73 else None),
            events_u32=ev_use,
            event_lens=el_use,
            desc_bk=desc_bk,
            cand_feat_bf16=(_as_bf16_opt(cand_feat_u16) if actor_is_v73 else None),
            legal_counts=legal_counts,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=False,
            kernel_ops=kernel_ops,
        )
        assert out_tgt.action_logits is not None and out_tgt.b2_wait_logits is not None
        enc_out = _unpack_encoded_b39(out_tgt.encoded, b_sz)
        chosen_local, next_key = _sample_rollout_action(
            out_tgt.action_logits, legal_counts, rng_key, apply_ood=apply_ood
        )
        return enc_out, out_tgt.b2_wait_logits, chosen_local, next_key

    rollout_beh_tick_fn = _make_beh_rollout_fn(
        actor_cfg, kernel_ops, ood_eps=ood_eps, rollout_temp=rollout_temp
    )

    @functools.partial(jax.jit, **donate_kw)
    def train_step_same_jit(
        state: BNetV73TrainState,
        encs: tuple[jax.Array, ...],
        b2s: tuple[jax.Array, ...],
        toks: tuple[jax.Array, ...],
        b1s: tuple[jax.Array, ...],
        b2ws: tuple[jax.Array, ...],
        rng_key: jax.Array,
    ) -> tuple[BNetV73TrainState, dict[str, jax.Array], jax.Array]:
        return _run_bnet_train_core(
            state,
            _concat_ticks(encs),
            _concat_ticks(b2s),
            _concat_ticks(toks),
            _concat_ticks(b1s),
            _concat_ticks(b2ws),
            rng_key,
        )

    @functools.partial(jax.jit, **donate_kw)
    def train_step_league_jit(
        state: BNetV73TrainState,
        target_actor_params: ParamsDict,
        toks: tuple[jax.Array, ...],
        evs: tuple[jax.Array, ...],
        ev_lens: tuple[jax.Array, ...],
        b1s: tuple[jax.Array, ...],
        b2ws: tuple[jax.Array, ...],
        rng_key: jax.Array,
        tok_exts: tuple[jax.Array, ...] | None = None,
    ) -> tuple[BNetV73TrainState, dict[str, jax.Array], jax.Array]:
        tok_u16 = _concat_ticks(toks)
        ev_u32 = _concat_ticks(evs)[:, :actor_max_ev]
        ev_len = jnp.minimum(_concat_ticks(ev_lens), jnp.int32(actor_max_ev))
        b1_u8 = _concat_ticks(b1s)
        b2_wait_u32 = _concat_ticks(b2ws)
        tok_ext_bf = (
            _as_bf16_opt(_concat_ticks(tok_exts))
            if (tok_exts is not None and actor_is_v73)
            else None
        )
        tok_bf = lax.bitcast_convert_type(tok_u16, jnp.bfloat16)
        # Run target Actor ONCE at full mega-batch B=eff_batch, skipping EditScorer completely.
        out_tgt = forward_model(
            target_actor_params,
            actor_cfg,
            tok_bf,
            tokens_ext_bf16=tok_ext_bf,
            events_u32=ev_u32,
            event_lens=ev_len,
            desc_bk=None,
            legal_counts=None,
            skip_value_head=True,
            skip_belief_heads=False,
            kernel_ops=kernel_ops,
        )
        assert out_tgt.b2_wait_logits is not None
        # Pass `out_tgt.encoded` directly (`enc_sb [n_sb, 128, W]` or `[B, 39, W]`):
        # `bnet_v73_loss` consumes 3-game `enc_sb` zero-unpack (eliminates 370 MB HBM unpack).
        return _run_bnet_train_core(
            state,
            out_tgt.encoded,
            out_tgt.b2_wait_logits,
            tok_u16,
            b1_u8,
            b2_wait_u32,
            rng_key,
        )

    @jax.jit
    def val_probe_jit(
        ema_params: ParamsDict,
        enc_final: jax.Array,
        b2_wait_logits: jax.Array,
        tok_u16: jax.Array,
        b1_u8: jax.Array,
        b2_wait_u32: jax.Array,
        rng_key: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        next_key, k_w, k_samp = jax.random.split(rng_key, 3)
        tok_bf = lax.bitcast_convert_type(tok_u16, jnp.bfloat16)
        opp_rii, gb, ex, opp_melds = extract_bnet_public_masks(tok_bf)
        tgt_4x37 = b1_u8.astype(jnp.int32)
        row_s = jnp.sum(tgt_4x37, axis=-1)
        col_s = jnp.sum(tgt_4x37, axis=-2)
        b2_mask = unpack_b2_bits(b2_wait_u32)
        wait_tgt = sample_wait_targets_from_mask(k_w, b2_mask, col_sums_37=col_s)
        _, aux = bnet_v73_loss(
            ema_params,
            bnet_cfg,
            enc_final,
            tgt_4x37,
            wait_tgt,
            row_s,
            col_s,
            b2_wait_logits=b2_wait_logits,
            opp_riichi=opp_rii,
            genbutsu_mask=gb,
            exhausted_mask=ex,
            rng_key=None,
            is_training=False,
        )
        samp = bnet_v73_sample_worlds(
            ema_params,
            bnet_cfg,
            k_samp,
            enc_final,
            row_s,
            col_s,
            b2_wait_logits=b2_wait_logits,
            opp_riichi=opp_rii,
            genbutsu_mask=gb,
            exhausted_mask=ex,
        )
        wait_lp, _ = bnet_v73_wait_log_probs(
            ema_params,
            bnet_cfg,
            enc_final.astype(jnp.bfloat16),
            samp.wait_u,
            b2_wait_logits=b2_wait_logits,
            opp_riichi=opp_rii,
            genbutsu_mask=gb,
            exhausted_mask=ex,
        )
        wait_probs = jnp.where(jnp.isfinite(wait_lp), jnp.exp(wait_lp), jnp.float32(0.0))
        return (
            samp.worlds,
            wait_probs,
            b2_mask,
            opp_rii,
            opp_melds,
            aux["bnet_nll_per_tile"],
            next_key,
        )

    return (
        rollout_same_tick_fn,
        rollout_beh_tick_fn,
        train_step_same_jit,
        train_step_league_jit,
        val_probe_jit,
    )


def _resolve_pending_ch(
    pending_ch: PendingCh,
    *,
    pool: Any,
    executor: ThreadPoolExecutor,
    pending_cpp: list[Future[Any] | None],
    ar_b: np.ndarray,
) -> None:
    """Materialize 1-tick-delayed `ch_local` and submit C++ `step_and_encode` on `executor`."""
    prev_c, prev_ch_dev, prev_aid_bk = pending_ch
    ch_host = np.asarray(jax.device_get(prev_ch_dev), dtype=np.int32)
    acts = np.ascontiguousarray(prev_aid_bk[ar_b, ch_host], dtype=np.int32)
    pending_cpp[prev_c] = executor.submit(
        pool.step_and_encode, prev_c, acts, True, True, True, False, False
    )


def _collect_rollout_ticks(
    pool: Any,
    stage_tuples: list[tuple[np.ndarray, ...]],
    aid_bk_views: list[np.ndarray],
    *,
    num_cohorts: int,
    ticks_per_step: int,
    step_fn: Any,
    actor_params: ParamsDict,
    same_actor: bool,
    executor: ThreadPoolExecutor,
    pending_cpp: list[Future[Any] | None],
    pending_ch: PendingCh | None,
    sharding: jax.sharding.SingleDeviceSharding,
    is_cpu: bool,
    ar_b: np.ndarray,
    rng_key: jax.Array,
    cohort_cursor: int,
    apply_ood: bool = False,
    collect_outputs: bool = True,
) -> tuple[
    tuple[tuple[jax.Array, ...], ...] | None,
    jax.Array,
    int,
    PendingCh | None,
]:
    """Collect `ticks_per_step` live ticks overlapping TPU execution with 1-tick-delayed D2H+C++."""
    encs: list[jax.Array] = []
    b2s: list[jax.Array] = []
    toks: list[jax.Array] = []
    tok_exts: list[jax.Array] = []
    evs: list[jax.Array] = []
    ev_lens: list[jax.Array] = []
    b1s: list[jax.Array] = []
    b2ws: list[jax.Array] = []

    for _ in range(ticks_per_step):
        c = cohort_cursor % num_cohorts
        cohort_cursor += 1
        # Single-cohort (num_cohorts == 1) wraps onto the same cohort: drain before re-reading.
        if pending_ch is not None and pending_ch[0] == c:
            _resolve_pending_ch(
                pending_ch, pool=pool, executor=executor, pending_cpp=pending_cpp, ar_b=ar_b
            )
            pending_ch = None
        fut = pending_cpp[c]
        if fut is not None:
            fut.result()
            pending_cpp[c] = None

        staged = _put_stage_tuple(stage_tuples[c], sharding, is_cpu=is_cpu)
        if len(staged) == 9:
            tok_u16, ev_u32, ev_len, desc_bk, lc, b1_u8, b2_u32, tok_ext_u16, cf_u16 = staged
        else:
            tok_u16, ev_u32, ev_len, desc_bk, lc, b1_u8, b2_u32 = staged
            tok_ext_u16, cf_u16 = None, None
        if same_actor:
            if tok_ext_u16 is not None:
                enc, b2w_l, ch_local, rng_key = step_fn(
                    actor_params,
                    tok_u16,
                    ev_u32,
                    ev_len,
                    desc_bk,
                    lc,
                    rng_key,
                    tok_ext_u16,
                    cf_u16,
                    apply_ood=apply_ood,
                )
            else:
                enc, b2w_l, ch_local, rng_key = step_fn(
                    actor_params,
                    tok_u16,
                    ev_u32,
                    ev_len,
                    desc_bk,
                    lc,
                    rng_key,
                    apply_ood=apply_ood,
                )
            _prefetch_d2h(ch_local)
            if collect_outputs:
                encs.append(enc)
                b2s.append(b2w_l)
                toks.append(tok_u16)
                b1s.append(b1_u8)
                b2ws.append(b2_u32)
        else:
            if tok_ext_u16 is not None:
                ch_local, rng_key = step_fn(
                    actor_params,
                    tok_u16,
                    ev_u32,
                    ev_len,
                    desc_bk,
                    lc,
                    rng_key,
                    tok_ext_u16,
                    cf_u16,
                    apply_ood=apply_ood,
                )
            else:
                ch_local, rng_key = step_fn(
                    actor_params,
                    tok_u16,
                    ev_u32,
                    ev_len,
                    desc_bk,
                    lc,
                    rng_key,
                    apply_ood=apply_ood,
                )
            _prefetch_d2h(ch_local)
            if collect_outputs:
                toks.append(tok_u16)
                evs.append(ev_u32)
                ev_lens.append(ev_len)
                b1s.append(b1_u8)
                b2ws.append(b2_u32)
                if tok_ext_u16 is not None:
                    tok_exts.append(tok_ext_u16)

        # While TPU executes cohort `c`, resolve the previous tick's finished D2H + launch C++ step.
        if pending_ch is not None:
            _resolve_pending_ch(
                pending_ch, pool=pool, executor=executor, pending_cpp=pending_cpp, ar_b=ar_b
            )
        pending_ch = (c, ch_local, aid_bk_views[c])

    if not collect_outputs:
        return None, rng_key, cohort_cursor, pending_ch
    if same_actor:
        return (
            (tuple(encs), tuple(b2s), tuple(toks), tuple(b1s), tuple(b2ws)),
            rng_key,
            cohort_cursor,
            pending_ch,
        )
    if tok_exts:
        return (
            (tuple(toks), tuple(evs), tuple(ev_lens), tuple(b1s), tuple(b2ws), tuple(tok_exts)),
            rng_key,
            cohort_cursor,
            pending_ch,
        )
    return (
        (tuple(toks), tuple(evs), tuple(ev_lens), tuple(b1s), tuple(b2ws)),
        rng_key,
        cohort_cursor,
        pending_ch,
    )


def _emit_train_log(
    *,
    step_i: int,
    states_seen_i: int,
    lr_fallback: float,
    aux_h: dict[str, float],
    t_mark: float,
    t_start_val: float,
    t_steady: float | None,
    steady_base: int,
    metrics_path: Path,
    total_steps: int,
    gate2: dict[str, float] | None = None,
    fsync: bool = False,
) -> dict[str, Any]:
    """Write ordered JSONL log record and concise stdout heartbeat."""
    lr_out = aux_h.pop("lr", lr_fallback)
    elapsed = max(1.0e-6, t_mark - t_start_val)
    rate = states_seen_i / elapsed
    if t_steady is not None and states_seen_i > steady_base:
        steady_rate = (states_seen_i - steady_base) / max(1.0e-6, t_mark - t_steady)
    else:
        steady_rate = rate
    rec: dict[str, Any] = {
        "step": step_i,
        "states_seen": states_seen_i,
        "states_per_sec": rate,
        "steady_states_per_sec": steady_rate,
        "lr": lr_out,
        **aux_h,
    }
    if gate2 is not None:
        rec["val"] = gate2
    _append_jsonl(metrics_path, rec, fsync=fsync)
    print(
        f"[step {step_i}/{total_steps}] states={states_seen_i:,} "
        f"rate={rec['states_per_sec']:,.0f}/s steady={rec['steady_states_per_sec']:,.0f}/s "
        f"loss={rec['loss']:.4f} tile_nll={rec['bnet_nll_per_tile']:.4f} "
        f"wait_ce={rec['loss_wait']:.4f}",
        flush=True,
    )
    return rec


def resolve_model_cfg_from_ckpt(
    ckpt_path: str | Path,
    requested: str = "auto",
    *,
    is_priv_qcritic: bool = False,
    wire_version: int | None = None,
) -> V72ModelConfig:
    """Infer full V72ModelConfig (preset + 7.4/no-event-gru flags) from safetensors header+metadata."""
    req = str(requested or "auto").strip().lower() or "auto"
    if req == "tiny":
        wv = 6 if wire_version is None else int(wire_version)
        return V72ModelConfig.from_preset("tiny", is_priv_qcritic=is_priv_qcritic, wire_version=wv)
    with st_safe_open(str(ckpt_path), framework="numpy") as f:
        ckpt_keys = list(f.keys())
        ckpt_shapes = {k: tuple(int(d) for d in f.get_slice(k).get_shape()) for k in ckpt_keys}
        ckpt_meta = dict(f.metadata() or {})
    return infer_model_cfg_from_ckpt(
        ckpt_keys,
        ckpt_shapes,
        preset=req,
        is_priv_qcritic=is_priv_qcritic,
        wire_version=wire_version,
        metadata=ckpt_meta,
    )


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    """Execute end-to-end pure-XLA B-Net v7.3 training loop with periodic Gate-2 probes."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    actor_cfg = resolve_model_cfg_from_ckpt(args.actor_ckpt, args.actor_arch, is_priv_qcritic=False)
    wire_version = int(actor_cfg.wire_version)
    bnet_cfg = BNetV73Config(
        enc_dim=actor_cfg.width,
        d_model=int(args.d_model),
        n_layers=int(args.n_layers),
        n_heads=int(args.n_heads),
        ffn_dim=int(args.ffn_dim),
        sf_rank=int(args.sf_rank),
        cond_dropout=float(args.cond_dropout),
        lambda_wait=float(args.lambda_wait),
        riichi_loss_weight=float(args.riichi_loss_weight),
    )
    device = jax.devices()[0]
    sharding = jax.sharding.SingleDeviceSharding(device)
    is_cpu = device.platform == "cpu"

    tpu_cfg = detect_tpu_kernel_config(backend=args.kernel_backend)
    _, kernel_ops = make_kernel_ops(
        tpu_cfg.backend, directed_graph_bias=actor_cfg.directed_graph_bias
    )
    kernel_ops_by_dir: dict[bool, dict[str, Any]] = {
        bool(actor_cfg.directed_graph_bias): kernel_ops
    }
    pack_actor_fn = _make_actor_packer(actor_cfg, kernel_ops)
    packer_by_cfg: dict[V72ModelConfig, Any | None] = {actor_cfg: pack_actor_fn}

    target_actor = _pack_actor_on_device(
        load_safetensors_params(args.actor_ckpt, actor_cfg, strict=True),
        pack_actor_fn,
        sharding,
    )

    league_entries: list[tuple[ParamsDict, V72ModelConfig]] = [(target_actor, actor_cfg)]
    if args.league_ckpts.strip():
        for raw_p in args.league_ckpts.split(","):
            p = raw_p.strip()
            if p:
                o_cfg = resolve_model_cfg_from_ckpt(p, "auto", is_priv_qcritic=False)
                o_dir = bool(o_cfg.directed_graph_bias)
                if o_dir not in kernel_ops_by_dir:
                    _, kernel_ops_by_dir[o_dir] = make_kernel_ops(
                        tpu_cfg.backend, directed_graph_bias=o_dir
                    )
                if o_cfg not in packer_by_cfg:
                    packer_by_cfg[o_cfg] = _make_actor_packer(o_cfg, kernel_ops_by_dir[o_dir])
                league_entries.append(
                    (
                        _pack_actor_on_device(
                            load_safetensors_params(p, o_cfg, strict=True),
                            packer_by_cfg[o_cfg],
                            sharding,
                        ),
                        o_cfg,
                    )
                )
    pool_wire_v = max(wire_version, *(int(c.wire_version) for _, c in league_entries))
    is_v73_train_pool = pool_wire_v >= WIRE_VERSION_V73
    is_v73_val_pool = wire_version >= WIRE_VERSION_V73

    state = init_bnet_v73_train_state(bnet_cfg, seed=int(args.seed))
    if args.resume_ckpt.strip():
        loaded_p, _, _ = load_bnet_v73_safetensors(
            args.resume_ckpt.strip(), cfg=bnet_cfg, strict=True
        )
        state = BNetV73TrainState(
            params=loaded_p,
            ema_params=loaded_p,
            adam_m=state.adam_m,
            adam_v=state.adam_v,
            step=state.step,
        )
    state = _place_train_state(state, sharding)

    cohort_batch = int(args.cohort_batch)
    batch_size = int(args.batch_size)
    ticks_per_step = max(1, (batch_size + cohort_batch - 1) // cohort_batch)
    eff_batch = ticks_per_step * cohort_batch
    total_steps = (
        int(args.max_steps)
        if int(args.max_steps) > 0
        else max(1, math.ceil(int(args.total_states) / eff_batch))
    )

    mext = _import_mahcu_tpu_ext()
    num_cohorts = max(1, int(args.num_cohorts))
    train_pool = _make_tpu_pool(
        mext,
        args.tables_dir,
        batch_per_cohort=cohort_batch,
        num_cohorts=num_cohorts,
        num_threads=int(args.num_threads),
        seed=int(args.seed),
        wire_version=pool_wire_v,
    )
    val_pool = _make_tpu_pool(
        mext,
        args.tables_dir,
        batch_per_cohort=cohort_batch,
        num_cohorts=1,
        num_threads=int(args.num_threads),
        seed=int(args.val_seed),
        wire_version=wire_version,
    )
    for c in range(num_cohorts):
        train_pool.reset_cohort(c, True, True)
    val_pool.reset_cohort(0, True, True)
    train_views = [train_pool.views(c) for c in range(num_cohorts)]
    val_views = [val_pool.views(0)]
    train_stage_tuples, train_aid_views = _build_stage_tuples(train_views, is_v73=is_v73_train_pool)
    val_stage_tuples, val_aid_views = _build_stage_tuples(val_views, is_v73=is_v73_val_pool)
    ar_cohort = np.arange(cohort_batch, dtype=np.int32)

    (
        rollout_same_tick_fn,
        rollout_beh_tick_fn,
        train_step_same_jit,
        train_step_league_jit,
        val_probe_jit,
    ) = _make_rollout_and_eval_fns(
        actor_cfg,
        bnet_cfg,
        kernel_ops,
        ood_eps=float(args.ood_eps),
        rollout_temp=float(args.rollout_temp),
        total_steps=total_steps,
        warmup_steps=int(args.warmup_steps),
        peak_lr=float(args.lr),
        min_lr=float(args.min_lr),
        weight_decay=float(args.weight_decay),
        grad_clip=float(args.grad_clip),
        ema_decay=float(args.ema_decay),
        donate_state=not is_cpu,
    )
    beh_fn_by_cfg: dict[V72ModelConfig, Any] = {actor_cfg: rollout_beh_tick_fn}
    for _, o_cfg in league_entries:
        if o_cfg not in beh_fn_by_cfg:
            beh_fn_by_cfg[o_cfg] = _make_beh_rollout_fn(
                o_cfg,
                kernel_ops_by_dir[bool(o_cfg.directed_graph_bias)],
                ood_eps=float(args.ood_eps),
                rollout_temp=float(args.rollout_temp),
            )

    preempt = {"requested": False}

    def _handle_sig(_signum: int, _frame: Any) -> None:
        preempt["requested"] = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    rng_key = jax.device_put(jax.random.PRNGKey(int(args.seed) ^ 0xB730001), sharding)
    best_nll = float("inf")
    last_gate2: dict[str, float] = {}
    cohort_cursor = 0
    val_cursor = 0
    pending_train: list[Future[Any] | None] = [None] * num_cohorts
    pending_val: list[Future[Any] | None] = [None]
    pending_ch_train: PendingCh | None = None
    pending_ch_val: PendingCh | None = None
    pending_aux: PendingAux | None = None
    val_ticks = max(1, (int(args.val_states) + cohort_batch - 1) // cohort_batch)
    use_ood = bool(float(args.ood_eps) > 0.0)
    steady_warmup_step = 2 if len(league_entries) > 1 else 1

    print(
        f"[bnet_v73] params={count_params(state.params):,} wire_v={wire_version} "
        f"pool_wire_v={pool_wire_v} eff_batch={eff_batch} "
        f"ticks_per_step={ticks_per_step} total_steps={total_steps} "
        f"league={len(league_entries)} ood_eps={args.ood_eps:.2f}",
        flush=True,
    )

    # WorkPool::parallel_for_dynamic is strictly non-reentrant across concurrent callers:
    # max_workers=1 serializes C++ host steps while still overlapping CPU cohort c with TPU cohort 1-c.
    xprof_dir = str(getattr(args, "profile_xprof_dir", "") or "").strip()
    xprof_active = False
    with ThreadPoolExecutor(max_workers=1) as pool_exec:
        try:
            # P1-07 FIX: stagger fixed val_bank across turn depths (ticks 24..144, taking 1 slice
            # every 24 ticks instead of consecutive ticks 25..28) so val_bank reflects the true
            # game-depth distribution (~15-20% Riichi seats instead of 3.69%).
            val_stride = 24
            target_val_b = val_ticks * cohort_batch
            n_val_slices = min(max(val_ticks, 6), target_val_b)
            base_take = target_val_b // n_val_slices
            rem_take = target_val_b % n_val_slices
            val_acc: tuple[list[jax.Array], ...] = ([], [], [], [], [])
            val_depths: list[int] = []
            for s_idx in range(n_val_slices):
                burn_ticks = val_stride if s_idx == 0 else val_stride - 1
                _, rng_key, val_cursor, pending_ch_val = _collect_rollout_ticks(
                    val_pool,
                    val_stage_tuples,
                    val_aid_views,
                    num_cohorts=1,
                    ticks_per_step=burn_ticks,
                    step_fn=rollout_same_tick_fn,
                    actor_params=target_actor,
                    same_actor=True,
                    executor=pool_exec,
                    pending_cpp=pending_val,
                    pending_ch=pending_ch_val,
                    sharding=sharding,
                    is_cpu=is_cpu,
                    ar_b=ar_cohort,
                    rng_key=rng_key,
                    cohort_cursor=val_cursor,
                    apply_ood=False,
                    collect_outputs=False,
                )
                slice_tuples, rng_key, val_cursor, pending_ch_val = _collect_rollout_ticks(
                    val_pool,
                    val_stage_tuples,
                    val_aid_views,
                    num_cohorts=1,
                    ticks_per_step=1,
                    step_fn=rollout_same_tick_fn,
                    actor_params=target_actor,
                    same_actor=True,
                    executor=pool_exec,
                    pending_cpp=pending_val,
                    pending_ch=pending_ch_val,
                    sharding=sharding,
                    is_cpu=is_cpu,
                    ar_b=ar_cohort,
                    rng_key=rng_key,
                    cohort_cursor=val_cursor,
                    apply_ood=False,
                    collect_outputs=True,
                )
                assert slice_tuples is not None
                take = base_take + (1 if s_idx < rem_take else 0)
                slack = cohort_batch - take
                start = (s_idx * slack) // max(n_val_slices - 1, 1) if slack > 0 else 0
                for ti in range(5):
                    arr_t = slice_tuples[ti][0]
                    val_acc[ti].append(
                        arr_t if take == cohort_batch else arr_t[start : start + take]
                    )
                val_depths.append((s_idx + 1) * val_stride)
            val_bank = tuple(_concat_ticks(tuple(xs)) for xs in val_acc)
            del val_acc, pending_ch_val
            val_target_counts_host = np.asarray(jax.device_get(val_bank[3]), dtype=np.int32)
            print(
                f"[bnet_v73] val_bank: N={val_target_counts_host.shape[0]} "
                f"across {n_val_slices} staggered depths={val_depths}",
                flush=True,
            )
            for idx_v, fut_v in enumerate(pending_val):
                if fut_v is not None:
                    fut_v.result()
                    pending_val[idx_v] = None

            # Reset wall-clock start AFTER val burn-in so states_per_sec reflects training only.
            t_start = time.perf_counter()
            t_steady_start: float | None = None
            steady_base_states = 0

            def _flush_pending_aux() -> None:
                nonlocal pending_aux
                if pending_aux is None:
                    return
                p_step, p_states, p_lr, p_aux, p_t = pending_aux
                p_aux_h = {k: float(v) for k, v in jax.device_get(p_aux).items()}
                _emit_train_log(
                    step_i=p_step,
                    states_seen_i=p_states,
                    lr_fallback=p_lr,
                    aux_h=p_aux_h,
                    t_mark=p_t,
                    t_start_val=t_start,
                    t_steady=t_steady_start,
                    steady_base=steady_base_states,
                    metrics_path=metrics_path,
                    total_steps=total_steps,
                    fsync=False,
                )
                pending_aux = None

            for step in range(1, total_steps + 1):
                if xprof_dir and step == 10 and not xprof_active:
                    jax.profiler.start_trace(xprof_dir)
                    xprof_active = True
                beh_actor, beh_cfg = league_entries[(step - 1) % len(league_entries)]
                # Single-pass Actor encode+act when behavior == target; fused B=eff_batch target
                # encode inside train_step_league_jit (skipping EditScorer) on league steps.
                same_actor = beh_actor is target_actor
                ticks, rng_key, cohort_cursor, pending_ch_train = _collect_rollout_ticks(
                    train_pool,
                    train_stage_tuples,
                    train_aid_views,
                    num_cohorts=num_cohorts,
                    ticks_per_step=ticks_per_step,
                    step_fn=rollout_same_tick_fn if same_actor else beh_fn_by_cfg[beh_cfg],
                    actor_params=target_actor if same_actor else beh_actor,
                    same_actor=same_actor,
                    executor=pool_exec,
                    pending_cpp=pending_train,
                    pending_ch=pending_ch_train,
                    sharding=sharding,
                    is_cpu=is_cpu,
                    ar_b=ar_cohort,
                    rng_key=rng_key,
                    cohort_cursor=cohort_cursor,
                    apply_ood=use_ood,
                    collect_outputs=True,
                )
                assert ticks is not None
                if same_actor:
                    state, aux, rng_key = train_step_same_jit(
                        state, ticks[0], ticks[1], ticks[2], ticks[3], ticks[4], rng_key
                    )
                else:
                    state, aux, rng_key = train_step_league_jit(
                        state,
                        target_actor,
                        ticks[0],
                        ticks[1],
                        ticks[2],
                        ticks[3],
                        ticks[4],
                        rng_key,
                        tok_exts=(ticks[5] if len(ticks) > 5 else None),
                    )
                del ticks

                states_seen = step * eff_batch
                do_val = (int(args.val_every) > 0 and step % int(args.val_every) == 0) or (
                    step == total_steps
                )
                do_log = (step % max(1, int(args.log_every)) == 0) or do_val or step == 1
                force_flush = do_val or step == total_steps or preempt["requested"]

                # Materialize 1-step-delayed previous aux AFTER current train_step_jit is enqueued
                # so jax.device_get(prev_aux) never stalls the TPU pipeline.
                _flush_pending_aux()

                if t_steady_start is None and step == steady_warmup_step:
                    t_steady_start = time.perf_counter()
                    steady_base_states = states_seen

                if do_log or do_val:
                    lr_val = cosine_lr_schedule(
                        step,
                        total_steps=total_steps,
                        warmup_steps=int(args.warmup_steps),
                        peak_lr=float(args.lr),
                        min_lr=float(args.min_lr),
                    )
                    if force_flush:
                        aux_h = {k: float(v) for k, v in jax.device_get(aux).items()}
                        t_log_mark = time.perf_counter()
                        gate2_rec: dict[str, float] | None = None
                        if do_val:
                            s_w, w_p, b2_m, o_rii, o_mc, val_nll, rng_key = val_probe_jit(
                                state.ema_params,
                                val_bank[0],
                                val_bank[1],
                                val_bank[2],
                                val_bank[3],
                                val_bank[4],
                                rng_key,
                            )
                            s_w_h, w_p_h, b2_m_h, o_rii_h, o_mc_h, val_nll_h = jax.device_get(
                                (s_w, w_p, b2_m, o_rii, o_mc, val_nll)
                            )
                            last_gate2 = compute_gate2_metrics(
                                sampled_worlds_4x37=np.asarray(s_w_h, dtype=np.int32),
                                target_counts_4x37=val_target_counts_host,
                                wait_probs_3x35=np.asarray(w_p_h, dtype=np.float32),
                                b2_wait_mask_3x34=np.asarray(b2_m_h, dtype=np.float32),
                                opp_riichi_3=np.asarray(o_rii_h, dtype=np.bool_),
                                opp_meld_counts_3=np.asarray(o_mc_h, dtype=np.int32),
                                nll_per_tile=float(val_nll_h),
                            )
                            gate2_rec = last_gate2
                            if last_gate2["bnet_nll_per_tile"] < best_nll:
                                best_nll = last_gate2["bnet_nll_per_tile"]
                                save_bnet_v73_safetensors(
                                    out_dir / "bnet_v73_best.safetensors",
                                    state.ema_params,
                                    bnet_cfg,
                                    wire_version=wire_version,
                                    raw_riichi_tenpai_rate=last_gate2["raw_riichi_tenpai_rate"],
                                    b2_wait_ece=last_gate2["b2_wait_ece"],
                                    opp_shanten_emd=last_gate2["opp_shanten_emd"],
                                    bnet_nll_per_tile=last_gate2["bnet_nll_per_tile"],
                                    extra_metadata={
                                        "step": step,
                                        "states_seen": states_seen,
                                        "actor_ckpt": str(args.actor_ckpt),
                                        "ood_eps": args.ood_eps,
                                        "riichi_wait_ece": (
                                            f"{last_gate2['riichi_wait_ece']:.6f}"
                                            if math.isfinite(last_gate2["riichi_wait_ece"])
                                            else "nan"
                                        ),
                                        "git_sha": get_git_sha(),
                                    },
                                )
                        _emit_train_log(
                            step_i=step,
                            states_seen_i=states_seen,
                            lr_fallback=lr_val,
                            aux_h=aux_h,
                            t_mark=t_log_mark,
                            t_start_val=t_start,
                            t_steady=t_steady_start,
                            steady_base=steady_base_states,
                            metrics_path=metrics_path,
                            total_steps=total_steps,
                            gate2=gate2_rec,
                            fsync=do_val,
                        )
                    else:
                        jax.tree_util.tree_map(_prefetch_d2h, aux)
                        pending_aux = (step, states_seen, lr_val, aux, time.perf_counter())

                do_save = (
                    (int(args.save_every) > 0 and step % int(args.save_every) == 0)
                    or step == total_steps
                    or preempt["requested"]
                )
                if do_save:
                    meta_extra = {
                        "step": step,
                        "states_seen": states_seen,
                        "actor_ckpt": str(args.actor_ckpt),
                        "ood_eps": args.ood_eps,
                        "riichi_wait_ece": (
                            f"{last_gate2['riichi_wait_ece']:.6f}"
                            if "riichi_wait_ece" in last_gate2
                            and math.isfinite(last_gate2["riichi_wait_ece"])
                            else "nan"
                        ),
                    }
                    save_bnet_v73_safetensors(
                        out_dir / "bnet_v73_latest.safetensors",
                        state.ema_params,
                        bnet_cfg,
                        wire_version=wire_version,
                        raw_riichi_tenpai_rate=last_gate2.get("raw_riichi_tenpai_rate"),
                        b2_wait_ece=last_gate2.get("b2_wait_ece"),
                        opp_shanten_emd=last_gate2.get("opp_shanten_emd"),
                        bnet_nll_per_tile=last_gate2.get("bnet_nll_per_tile"),
                        extra_metadata=meta_extra,
                    )
                    if int(args.save_every) > 0 and step % int(args.save_every) == 0:
                        save_bnet_v73_safetensors(
                            out_dir / f"bnet_v73_step{step}.safetensors",
                            state.ema_params,
                            bnet_cfg,
                            wire_version=wire_version,
                            raw_riichi_tenpai_rate=last_gate2.get("raw_riichi_tenpai_rate"),
                            b2_wait_ece=last_gate2.get("b2_wait_ece"),
                            opp_shanten_emd=last_gate2.get("opp_shanten_emd"),
                            bnet_nll_per_tile=last_gate2.get("bnet_nll_per_tile"),
                            extra_metadata=meta_extra,
                        )
                if xprof_active and (step == 28 or step == total_steps or preempt["requested"]):
                    jax.block_until_ready(state.step)
                    jax.profiler.stop_trace()
                    xprof_active = False
                if preempt["requested"]:
                    break

            _flush_pending_aux()
        finally:
            if xprof_active:
                jax.block_until_ready(state.step)
                jax.profiler.stop_trace()
                xprof_active = False
            for fut in pending_train + pending_val:
                if fut is not None:
                    fut.result()

    return {"best_nll": best_nll, "last_gate2": last_gate2, "not_tenpai_id": BNET_NOT_TENPAI}


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
