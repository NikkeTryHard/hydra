"""Standalone TPU §18.4 Kill-Gate Diagnostic for Distinct-Action Paired Placement PG.

Measures all 5 Deep Report #6 §18.4 kill-gate metrics separately across Total / First / Top-2 /
Avoid4 on frozen actor checkpoints using FP64 split-batch cosine `rho`, `SNR_B`, jackknife SE,
`eSNR/s`, `(SNR / extra_dec)`, and paired zero-bias t-tests (`max|z| < 2.8`, `chi2_ratio < 1.5`)
against single-rollout REINFORCE `g_std` on identical roots.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))

from hydra3_tpu.config import (  # noqa: E402
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    V72ModelConfig,
    detect_tpu_kernel_config,
    infer_model_cfg_from_ckpt,
    wire_has_cand_feat,
    wire_has_tok_ext,
)
from hydra3_tpu.model import ParamsDict, forward_model  # noqa: E402
from hydra3_tpu.paired_pg import (  # noqa: E402
    PLACEMENT_COMPONENTS,
    make_rollout_step_fn,
    map_local_to_ext_actions,
    paired_pg_component_grads,
    placement_contrast_components,
    placement_utility_components,
    rollout_paired_continuations_tpu,
    rollout_single_continuations_tpu,
    sample_distinct_action_pair_np,
    single_rollout_component_grads,
)
from hydra3_tpu.rl_loss import sample_gumbel_actions_dense_bk  # noqa: E402
from hydra3_tpu.safetensors_io import init_model_params, load_safetensors_params  # noqa: E402

STRATA: tuple[str, str, str] = ("uniform", "south", "s34_close")
_BASE_COMPONENTS: tuple[str, str, str] = ("first", "top2", "avoid4")
_ROUND_LABELS: tuple[str, ...] = ("E1", "E2", "E3", "E4", "S1", "S2", "S3", "S4", "W+")
DEFAULT_BURN_IN_TICKS: int = 640
DEFAULT_WAVE_DECORR_TICKS: int = 400
DEFAULT_MAX_COLLECT_TICKS: int = 2048
Z_BIAS_THRESHOLD: float = 2.8
CHI2_BIAS_THRESHOLD: float = 1.5
MIN_ESNR_PROMOTE_RATIO: float = 1.15
MIN_L_CORR_PROMOTE: float = 0.20
MIN_L_CONTRAST_RATE: float = 0.01
MIN_Z_NE_MEAN: float = 0.02


def flatten_params_f64(
    tree: Mapping[str, Any], keys: Sequence[str] | None = None
) -> tuple[np.ndarray, list[str], dict[str, slice]]:
    """Flatten a parameter/gradient dict deterministically to 1D FP64 with per-key slices."""
    ordered = list(keys) if keys is not None else sorted(tree)
    parts: list[np.ndarray] = []
    slices: dict[str, slice] = {}
    off = 0
    for k in ordered:
        arr = np.asarray(tree[k], dtype=np.float64).reshape(-1)
        slices[k] = slice(off, off + int(arr.size))
        parts.append(arr)
        off += int(arr.size)
    if not parts:
        return np.zeros((0,), dtype=np.float64), ordered, slices
    return np.concatenate(parts, axis=0), ordered, slices


def compute_split_batch_snr(
    grads_a: Sequence[np.ndarray], grads_b: Sequence[np.ndarray], wave_secs: Sequence[float]
) -> dict[str, float]:
    """Exact FP64 split-batch cosine `rho`, jackknife SE, `SNR_B`, and `eSNR/s`."""
    k_cnt = len(grads_a)
    if k_cnt == 0 or len(grads_b) != k_cnt or len(wave_secs) != k_cnt:
        raise ValueError(f"Mismatched wave counts: {k_cnt}, {len(grads_b)}, {len(wave_secs)}")
    dots = np.empty((k_cnt,), dtype=np.float64)
    n2_a = np.empty((k_cnt,), dtype=np.float64)
    n2_b = np.empty((k_cnt,), dtype=np.float64)
    for i in range(k_cnt):
        ga = np.asarray(grads_a[i], dtype=np.float64).reshape(-1)
        gb = np.asarray(grads_b[i], dtype=np.float64).reshape(-1)
        dots[i], n2_a[i], n2_b[i] = (
            float(np.dot(ga, gb)),
            float(np.dot(ga, ga)),
            float(np.dot(gb, gb)),
        )

    num, den = float(np.mean(dots)), 0.5 * float(np.mean(n2_a + n2_b))
    rho = num / max(den, 1.0e-30)
    rho_c = min(max(rho, -0.999999), 0.999999)
    snr_b = (2.0 * rho_c) / max(1.0 - rho_c, 1.0e-12) if rho_c > 0.0 else 0.0

    rho_se = 0.0
    if k_cnt >= 2:
        tot_n, tot_d = float(np.sum(dots)), 0.5 * float(np.sum(n2_a + n2_b))
        jk = np.array(
            [
                (tot_n - dots[i]) / max(tot_d - 0.5 * (n2_a[i] + n2_b[i]), 1.0e-30)
                for i in range(k_cnt)
            ],
            dtype=np.float64,
        )
        rho_se = math.sqrt(((k_cnt - 1.0) / float(k_cnt)) * float(np.sum((jk - np.mean(jk)) ** 2)))

    ws = np.asarray(wave_secs, dtype=np.float64)
    w_mean = max(float(np.mean(ws)), 1.0e-9)
    return {
        "k_waves": float(k_cnt),
        "rho": float(rho),
        "rho_se": float(rho_se),
        "snr_b": float(snr_b),
        "wave_ms_mean": float(w_mean * 1000.0),
        "wave_ms_p50": float(max(float(np.median(ws)), 1.0e-9) * 1000.0),
        "esnr_per_s": float(snr_b / w_mean),
        "mean_grad_norm2": float(den),
    }


def compute_paired_zero_bias_test(
    delta_g_waves: Sequence[np.ndarray],
    base_mean_vec: np.ndarray,
    scorer_w_out_slice: slice | None = None,
    *,
    base_waves: Sequence[np.ndarray] | None = None,
    n_rademacher: int = 10,
    seed: int = 2026,
    z_threshold: float = Z_BIAS_THRESHOLD,
    chi2_threshold: float = CHI2_BIAS_THRESHOLD,
) -> dict[str, Any]:
    """Exact paired mean-gradient zero-bias t-test & global chi2-ratio test across K waves.

    When `base_waves` is supplied, projects each wave `k` onto the strictly out-of-fold
    leave-one-wave-out direction `u_sig^{(-k)}` (and `scorer_w_out^{(-k)}`) so finite-sample
    variance reduction (`Var(g_pair) < Var(g_std)`) never induces in-sample selection bias.
    """
    k_cnt = len(delta_g_waves)
    if k_cnt < 2:
        raise ValueError(f"Paired zero-bias test requires K >= 2 waves, got {k_cnt}")
    mat = np.stack([np.asarray(v, dtype=np.float64).reshape(-1) for v in delta_g_waves], axis=0)
    dim = int(mat.shape[1])
    mean_dg = np.mean(mat, axis=0)
    centered = mat - mean_dg[None, :]
    mean_n2 = float(np.dot(mean_dg, mean_dg))
    cov_tr_k = float(np.sum(centered * centered)) / float(k_cnt * (k_cnt - 1))
    chi2_ratio = (
        (0.0 if mean_n2 <= 1.0e-30 else float("inf")) if cov_tr_k <= 1.0e-30 else mean_n2 / cov_tr_k
    )

    def _z_from_proj(proj: np.ndarray) -> float:
        m_j = float(np.mean(proj))
        se_j = float(np.std(proj, ddof=1)) / math.sqrt(float(k_cnt))
        if se_j <= 1.0e-30:
            return 0.0 if abs(m_j) <= 1.0e-15 else float("inf")
        return float(m_j / se_j)

    per_dir_z: dict[str, float] = {}
    if base_waves is not None:
        if len(base_waves) != k_cnt:
            raise ValueError(f"base_waves length {len(base_waves)} != delta_g_waves length {k_cnt}")
        bmat = np.stack([np.asarray(v, dtype=np.float64).reshape(dim) for v in base_waves], axis=0)
        bsum = np.sum(bmat, axis=0)
        proj_sig = np.empty((k_cnt,), dtype=np.float64)
        proj_w = np.empty((k_cnt,), dtype=np.float64) if scorer_w_out_slice is not None else None
        has_w = False
        for k_i in range(k_cnt):
            loo = bsum - bmat[k_i]
            ln = float(np.linalg.norm(loo))
            u_k = (loo / ln) if ln > 1.0e-30 else np.eye(1, dim, dtype=np.float64)[0]
            proj_sig[k_i] = float(np.dot(mat[k_i], u_k))
            if scorer_w_out_slice is not None and proj_w is not None:
                sub = loo[scorer_w_out_slice]
                sn = float(np.linalg.norm(sub))
                if sn > 1.0e-30:
                    proj_w[k_i] = float(np.dot(mat[k_i, scorer_w_out_slice], sub / sn))
                    has_w = True
                elif sub.size > 0:
                    proj_w[k_i] = float(np.sum(mat[k_i, scorer_w_out_slice])) / math.sqrt(
                        float(sub.size)
                    )
                    has_w = True
                else:
                    proj_w[k_i] = 0.0
        per_dir_z["u_sig"] = _z_from_proj(proj_sig)
        if has_w and proj_w is not None:
            per_dir_z["scorer_w_out"] = _z_from_proj(proj_w)
    else:
        bm = np.asarray(base_mean_vec, dtype=np.float64).reshape(dim)
        bm_norm = float(np.linalg.norm(bm))
        u_sig = (bm / bm_norm) if bm_norm > 1.0e-30 else np.eye(1, dim, dtype=np.float64)[0]
        per_dir_z["u_sig"] = _z_from_proj(mat @ u_sig)
        if scorer_w_out_slice is not None:
            sub = bm[scorer_w_out_slice]
            sn = float(np.linalg.norm(sub))
            if sn > 1.0e-30:
                per_dir_z["scorer_w_out"] = _z_from_proj(mat[:, scorer_w_out_slice] @ (sub / sn))
            elif sub.size > 0:
                per_dir_z["scorer_w_out"] = _z_from_proj(
                    np.sum(mat[:, scorer_w_out_slice], axis=-1) / math.sqrt(float(sub.size))
                )

    rng = np.random.default_rng(int(seed))
    inv_sd = 1.0 / math.sqrt(float(max(dim, 1)))
    for r_idx in range(int(n_rademacher)):
        rad = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(dim,)) * inv_sd
        per_dir_z[f"rad_{r_idx}"] = _z_from_proj(mat @ rad)

    max_abs_z = max((abs(v) for v in per_dir_z.values()), default=0.0)
    passed = bool((max_abs_z < float(z_threshold)) and (chi2_ratio < float(chi2_threshold)))
    return {
        "k_waves": int(k_cnt),
        "max_abs_z": float(max_abs_z),
        "chi2_ratio": float(chi2_ratio),
        "per_dir_z": per_dir_z,
        "z_threshold": float(z_threshold),
        "chi2_threshold": float(chi2_threshold),
        "passed": passed,
    }


def _safe_pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    xf, yf = (
        np.asarray(x, dtype=np.float64).reshape(-1),
        np.asarray(y, dtype=np.float64).reshape(-1),
    )
    if xf.size < 2:
        return 0.0
    xc, yc = xf - float(np.mean(xf)), yf - float(np.mean(yf))
    den = math.sqrt(float(np.dot(xc, xc)) * float(np.dot(yc, yc)))
    return float(np.clip(float(np.dot(xc, yc)) / den, -1.0, 1.0)) if den > 1.0e-30 else 0.0


def _softmax_legal_f64(logits_np: np.ndarray, lc_np: np.ndarray) -> np.ndarray:
    valid = np.arange(logits_np.shape[-1], dtype=np.int32)[None, :] < lc_np[:, None]
    rmax = np.max(np.where(valid, logits_np, -1.0e30), axis=-1, keepdims=True)
    exp_s = np.where(valid, np.exp(np.where(valid, logits_np - rmax, -1.0e30)), 0.0)
    return exp_s / np.maximum(np.sum(exp_s, axis=-1, keepdims=True), 1.0e-30)


def _stratum_mask(views: Mapping[str, Any], stratum: str) -> np.ndarray:
    base = np.asarray(views["legal_counts"], dtype=np.int32) >= 1
    if stratum == "uniform":
        return base
    round_idx = np.asarray(views["round_key"], dtype=np.int32) >> 8
    if stratum == "south":
        return base & (round_idx >= 4)
    if stratum == "s34_close":
        sc4 = np.asarray(views["scores4"], dtype=np.int32)
        seat = np.clip(np.asarray(views["actor_seat"], dtype=np.int32), 0, 3)
        sorted_sc = np.sort(sc4, axis=-1)
        gap_34 = sorted_sc[:, 1] - sorted_sc[:, 0]
        hero_sc = sc4[np.arange(sc4.shape[0]), seat]
        return base & (round_idx >= 6) & (gap_34 <= 80) & ((hero_sc - sorted_sc[:, 0]) <= 80)
    raise ValueError(f"Unknown stratum: {stratum!r}")


def _resolve_kernel_ops(
    actor_cfg: V72ModelConfig,
    *,
    kernel_backend: str = "auto",
    synthetic_smoke: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Resolve TPU Mosaic Pallas `(train_ops, rollout_ops, backend_name)` with safe CPU/XLA fallback."""
    if synthetic_smoke or kernel_backend == "xla":
        return {}, {}, "xla"
    req_backend = "tier2" if kernel_backend == "auto" else str(kernel_backend)
    kcfg = detect_tpu_kernel_config(req_backend)  # type: ignore[arg-type]
    if kcfg.backend == "xla" or (int(actor_cfg.width) % 128 != 0):
        return {}, {}, "xla"
    from hydra3_tpu.kernels.dispatch import make_kernel_ops

    tr_ops, ro_ops = make_kernel_ops(
        kcfg.backend, directed_graph_bias=bool(actor_cfg.directed_graph_bias)
    )
    return tr_ops, ro_ops, str(kcfg.backend)


def _make_actor_helpers(
    actor_cfg: V72ModelConfig,
    *,
    train_ops: dict[str, Any] | None = None,
    rollout_ops: dict[str, Any] | None = None,
) -> dict[str, Any]:
    has_ext = wire_has_tok_ext(actor_cfg.wire_version)
    has_cf = wire_has_cand_feat(actor_cfg.wire_version)

    def _to_bf16(x: jax.Array | None) -> jax.Array | None:
        if x is None:
            return None
        return (
            jax.lax.bitcast_convert_type(x, jnp.bfloat16)
            if x.dtype == jnp.uint16
            else x.astype(jnp.bfloat16)
        )

    def _fwd_impl(
        params: ParamsDict, batch: Mapping[str, Any], ops: dict[str, Any] | None
    ) -> jax.Array:
        out = forward_model(
            params,
            actor_cfg,
            _to_bf16(batch["tok_pub"]),  # type: ignore[arg-type]
            tokens_ext_bf16=_to_bf16(batch.get("tok_ext")) if has_ext else None,
            events_u32=batch["events_u32"],
            event_lens=batch["event_lens"],
            desc_bk=batch["desc_bk"],
            cand_feat_bf16=_to_bf16(batch.get("cand_feat")) if has_cf else None,
            legal_counts=batch["legal_counts"],
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            skip_q_pub_head=True,
            kernel_ops=ops,
        )
        assert out.action_logits is not None
        return out.action_logits

    def _fwd_rollout(params: ParamsDict, batch: Mapping[str, Any]) -> jax.Array:
        return _fwd_impl(params, batch, rollout_ops)

    def _fwd_train(params: ParamsDict, batch: Mapping[str, Any]) -> jax.Array:
        return _fwd_impl(params, batch, train_ops)

    @jax.jit
    def _logits_and_sample(
        params: ParamsDict,
        tok_u16: jax.Array,
        ext_u16: jax.Array | None,
        ev: jax.Array,
        evl: jax.Array,
        dbk: jax.Array,
        cf_u16: jax.Array | None,
        lc: jax.Array,
        key: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        logits = _fwd_rollout(
            params,
            {
                "tok_pub": tok_u16,
                "tok_ext": ext_u16,
                "events_u32": ev,
                "event_lens": evl,
                "desc_bk": dbk,
                "cand_feat": cf_u16,
                "legal_counts": lc,
            },
        )
        ch_loc, _, _, _ = sample_gumbel_actions_dense_bk(key, logits, None, lc)
        return logits, ch_loc

    @jax.jit
    def _pair_grads(
        p: ParamsDict, b: Mapping[str, Any], f: jax.Array, t: jax.Array, a: jax.Array
    ) -> dict[str, Any]:
        grads = paired_pg_component_grads(p, _fwd_train, b, f, t, a)
        return {k: grads[k] for k in _BASE_COMPONENTS}

    @jax.jit
    def _std_grads(
        p: ParamsDict, b: Mapping[str, Any], f: jax.Array, t: jax.Array, a: jax.Array
    ) -> dict[str, Any]:
        grads = single_rollout_component_grads(p, _fwd_train, b, f, t, a)
        return {k: grads[k] for k in _BASE_COMPONENTS}

    return {
        "logits_and_sample": _logits_and_sample,
        "pair_step": make_rollout_step_fn(actor_cfg, paired_gumbel=True, kernel_ops=rollout_ops),
        "std_step": make_rollout_step_fn(actor_cfg, paired_gumbel=False, kernel_ops=rollout_ops),
        "pair_grads": _pair_grads,
        "std_grads": _std_grads,
        "has_ext": has_ext,
        "has_cf": has_cf,
    }


def _step_cohort0(
    pool: Any, actor_params: ParamsDict, helpers: Mapping[str, Any], key: jax.Array
) -> tuple[np.ndarray, np.ndarray]:
    v = pool.views(0)
    bc = int(pool.batch_per_cohort)
    tok_key = "tok_pub_pad128_u16" if "tok_pub_pad128_u16" in v else "tok_pub_u16"
    key, sk = jax.random.split(key)
    logits_j, ch_j = helpers["logits_and_sample"](
        actor_params,
        jnp.asarray(v[tok_key]),
        jnp.asarray(v["tok_ext_u16"]) if (helpers["has_ext"] and "tok_ext_u16" in v) else None,
        jnp.asarray(v["events_u32"]),
        jnp.asarray(v["event_lens"]),
        jnp.asarray(v["desc_bk"]),
        jnp.asarray(v["cand_feat_u16"]) if (helpers["has_cf"] and "cand_feat_u16" in v) else None,
        jnp.asarray(v["legal_counts"]),
        sk,
    )
    acts = map_local_to_ext_actions(
        v, np.asarray(ch_j, dtype=np.int32), np.asarray(v["legal_counts"], dtype=np.int32) > 0, bc
    )
    return np.asarray(logits_j, dtype=np.float32), acts


def _advance_cohort0(
    pool: Any,
    actor_params: ParamsDict,
    helpers: Mapping[str, Any],
    *,
    n_ticks: int,
    key: jax.Array,
    stagger_reset: bool = False,
    stagger_seed: int = 0,
) -> jax.Array:
    """Advance cohort 0 on-policy for `n_ticks`, optionally staggering lane ages across E1..S4."""
    steps = max(0, int(n_ticks))
    if steps <= 0:
        return key
    bc = int(pool.batch_per_cohort)
    reset_buckets: dict[int, np.ndarray] = {}
    rng: np.random.Generator | None = None
    if stagger_reset and steps >= 16 and hasattr(pool, "reset_lanes_from_kyoku_specs"):
        rng = np.random.default_rng(int(stagger_seed) & 0xFFFFFFFF)
        # Stratify even and odd lane banks independently across [0, steps) so each ping-pong bank
        # starts Wave 0 uniformly distributed across the full E1..S4 hanchan lifecycle.
        lane_groups = [
            rng.permutation(np.arange(0, bc, 2, dtype=np.int32)),
            rng.permutation(np.arange(1, bc, 2, dtype=np.int32)),
        ]
        by_tick: dict[int, list[int]] = {}
        for grp in lane_groups:
            n_g = int(grp.size)
            if n_g == 0:
                continue
            r_ticks = np.floor(
                ((np.arange(n_g, dtype=np.float64) + rng.random(n_g)) / float(n_g)) * float(steps)
            ).astype(np.int32)
            r_ticks = np.clip(r_ticks, 0, steps - 1)
            for lane_id, t_val in zip(grp.tolist(), r_ticks.tolist()):
                if t_val > 0:
                    by_tick.setdefault(t_val, []).append(lane_id)
        for t_val, l_ids in by_tick.items():
            reset_buckets[t_val] = np.ascontiguousarray(l_ids, dtype=np.int32)

    for tick in range(steps):
        lanes_to_reset = reset_buckets.get(tick)
        if lanes_to_reset is not None and lanes_to_reset.size > 0 and rng is not None:
            n_r = int(lanes_to_reset.size)
            dealers = rng.integers(0, 4, size=(n_r,), dtype=np.int32)
            seeds = rng.integers(1, (1 << 63) - 1, size=(n_r,), dtype=np.uint64)
            pool.reset_lanes_from_kyoku_specs(
                0,
                lanes_to_reset,
                np.zeros((n_r,), dtype=np.int32),
                np.zeros((n_r,), dtype=np.int32),
                np.zeros((n_r,), dtype=np.int32),
                np.full((n_r, 4), 250, dtype=np.int32),
                np.ascontiguousarray(dealers, dtype=np.int32),
                np.ascontiguousarray(seeds, dtype=np.uint64),
                encode_priv=False,
                skip_compact=True,
                scores_in_pts=False,
            )
        key, sk = jax.random.split(key)
        _, acts_w = _step_cohort0(pool, actor_params, helpers, sk)
        pool.step_and_encode(
            0,
            acts_w,
            encode_priv=False,
            auto_reset=True,
            skip_compact=True,
            stop_at_kyoku=False,
            compute_aivat=False,
            encode_belief=False,
        )
    return key


def _warmup_jits(
    *,
    pool: Any | None,
    actor_params: ParamsDict,
    actor_cfg: V72ModelConfig,
    helpers: Mapping[str, Any],
    half_pairs: int,
    synthetic_smoke: bool,
) -> float:
    """Run untimed warmup of all rollout & gradient JITs with exact Wave-0 shapes/dtypes."""
    t0 = time.perf_counter()
    has_ext = bool(helpers["has_ext"])
    has_cf = bool(helpers["has_cf"])
    wkey = jax.random.PRNGKey(0)

    if not synthetic_smoke:
        assert pool is not None
        v0 = pool.views(0)
        bc = int(pool.batch_per_cohort)
        use_ext = has_ext and ("tok_ext_u16" in v0)
        use_cf = has_cf and ("cand_feat_u16" in v0)
        tok_key = "tok_pub_pad128_u16" if "tok_pub_pad128_u16" in v0 else "tok_pub_u16"

        out_ls = helpers["logits_and_sample"](
            actor_params,
            jnp.asarray(v0[tok_key]),
            jnp.asarray(v0["tok_ext_u16"]) if use_ext else None,
            jnp.asarray(v0["events_u32"]),
            jnp.asarray(v0["event_lens"]),
            jnp.asarray(v0["desc_bk"]),
            jnp.asarray(v0["cand_feat_u16"]) if use_cf else None,
            jnp.asarray(v0["legal_counts"]),
            wkey,
        )
        jax.block_until_ready(out_ls)

        b_pair = min(bc - (bc % 2), 2 * int(half_pairs))
        out_ps = helpers["pair_step"](
            actor_params,
            jnp.asarray(v0[tok_key][:b_pair]),
            jnp.asarray(v0["tok_ext_u16"][:b_pair]) if use_ext else None,
            jnp.asarray(v0["events_u32"][:b_pair]),
            jnp.asarray(v0["event_lens"][:b_pair]),
            jnp.asarray(v0["desc_bk"][:b_pair]),
            jnp.asarray(v0["cand_feat_u16"][:b_pair]) if use_cf else None,
            jnp.asarray(v0["legal_counts"][:b_pair]),
            wkey,
        )
        jax.block_until_ready(out_ps)

        b_std = min(bc, int(half_pairs))
        out_ss = helpers["std_step"](
            actor_params,
            jnp.asarray(v0[tok_key][:b_std]),
            jnp.asarray(v0["tok_ext_u16"][:b_std]) if use_ext else None,
            jnp.asarray(v0["events_u32"][:b_std]),
            jnp.asarray(v0["event_lens"][:b_std]),
            jnp.asarray(v0["desc_bk"][:b_std]),
            jnp.asarray(v0["cand_feat_u16"][:b_std]) if use_cf else None,
            jnp.asarray(v0["legal_counts"][:b_std]),
            wkey,
        )
        jax.block_until_ready(out_ss)

        base_b: dict[str, Any] = {
            "tok_pub": jnp.asarray(v0[tok_key][:half_pairs]),
            "events_u32": jnp.asarray(v0["events_u32"][:half_pairs]),
            "event_lens": jnp.asarray(v0["event_lens"][:half_pairs]),
            "desc_bk": jnp.asarray(v0["desc_bk"][:half_pairs]),
            "legal_counts": jnp.asarray(v0["legal_counts"][:half_pairs]),
        }
        if use_ext:
            base_b["tok_ext"] = jnp.asarray(v0["tok_ext_u16"][:half_pairs])
        if use_cf:
            base_b["cand_feat"] = jnp.asarray(v0["cand_feat_u16"][:half_pairs])
    else:
        ev_len = int(actor_cfg.max_events)
        base_b = {
            "tok_pub": jnp.zeros((half_pairs, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=jnp.bfloat16),
            "events_u32": jnp.zeros((half_pairs, ev_len), dtype=jnp.uint32),
            "event_lens": jnp.ones((half_pairs,), dtype=jnp.int32),
            "desc_bk": jnp.zeros((half_pairs, 32, 16), dtype=jnp.int8),
            "legal_counts": jnp.full((half_pairs,), 2, dtype=jnp.int32),
        }
        out_ls = helpers["logits_and_sample"](
            actor_params,
            base_b["tok_pub"],
            None,
            base_b["events_u32"],
            base_b["event_lens"],
            base_b["desc_bk"],
            None,
            base_b["legal_counts"],
            wkey,
        )
        jax.block_until_ready(out_ls)

    z_i32 = jnp.zeros((half_pairs,), dtype=jnp.int32)
    o_i32 = jnp.ones((half_pairs,), dtype=jnp.int32)
    z_f32 = jnp.zeros((half_pairs,), dtype=jnp.float32)
    o_bool = jnp.ones((half_pairs,), dtype=jnp.bool_)

    out_pg = helpers["pair_grads"](
        actor_params,
        {
            **base_b,
            "act_a": z_i32,
            "act_b": o_i32,
            "z_ne": jnp.full((half_pairs,), 0.5, dtype=jnp.float32),
            "active_mask": o_bool,
        },
        z_f32,
        z_f32,
        z_f32,
    )
    jax.block_until_ready(out_pg)

    out_sg = helpers["std_grads"](
        actor_params,
        {**base_b, "act_std": z_i32, "active_mask": o_bool},
        z_f32,
        z_f32,
        z_f32,
    )
    jax.block_until_ready(out_sg)
    return float(time.perf_counter() - t0)


def _collect_live_roots(
    pool: Any,
    actor_params: ParamsDict,
    helpers: Mapping[str, Any],
    *,
    n_roots: int,
    stratum: str,
    seed: int,
    max_ticks: int = DEFAULT_MAX_COLLECT_TICKS,
    wave_idx: int = 0,
    last_sampled_gen: np.ndarray | None = None,
) -> dict[str, Any]:
    """Advance cohort 0 and snapshot `n_roots` strictly-independent roots matching `stratum`."""
    bc = int(pool.batch_per_cohort)
    v0 = pool.views(0)
    tok_key = "tok_pub_pad128_u16" if "tok_pub_pad128_u16" in v0 else "tok_pub_u16"
    use_ext = bool(helpers["has_ext"]) and ("tok_ext_u16" in v0)
    use_cf = bool(helpers["has_cf"]) and ("cand_feat_u16" in v0)
    has_qgen = "quad_gen" in v0
    has_rkey = "round_key" in v0
    use_lane_bank = (stratum == "uniform") and (bc >= 2 * n_roots)
    bank_mask = (np.arange(bc, dtype=np.int32) % 2) == (int(wave_idx) % 2)
    max_per_tick = max(1, (int(n_roots) + 15) // 16)

    key = jax.random.PRNGKey(int(seed) & 0xFFFFFFFF)
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    pool.clear_fork_snaps()

    collected = 0
    ticks_used = 0
    stratum_leaks = 0
    used_lanes = np.zeros((bc,), dtype=np.bool_)
    ev_len0 = int(v0["events_u32"].shape[1])
    root_tok = np.empty((n_roots, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16)
    root_ext = np.empty((n_roots, SEQ_LEN, 16), dtype=np.uint16) if use_ext else None
    root_cf = np.empty((n_roots, 32, 16), dtype=np.uint16) if use_cf else None
    root_ev = np.empty((n_roots, ev_len0), dtype=np.uint32)
    root_evl = np.empty((n_roots,), dtype=np.int32)
    root_dbk = np.empty((n_roots, 32, 16), dtype=np.int8)
    root_lc = np.empty((n_roots,), dtype=np.int32)
    root_logits = np.empty((n_roots, 32), dtype=np.float32)
    root_rounds = np.full((n_roots,), -1, dtype=np.int32)
    root_lanes = np.empty((n_roots,), dtype=np.int32)
    root_qgens = np.full((n_roots,), -1, dtype=np.int64)

    for tick in range(int(max_ticks)):
        ticks_used = tick + 1
        v = pool.views(0)
        key, sk = jax.random.split(key)
        logits_np, acts = _step_cohort0(pool, actor_params, helpers, sk)
        mask = _stratum_mask(v, stratum)
        if has_qgen and last_sampled_gen is not None:
            qgen = np.asarray(v["quad_gen"], dtype=np.int64)
            fresh_hanchan = qgen != last_sampled_gen
        else:
            qgen = None
            fresh_hanchan = np.ones((bc,), dtype=np.bool_)

        if tick < max_ticks // 2:
            avail = mask & (~used_lanes) & fresh_hanchan
            if use_lane_bank:
                bank_avail = avail & bank_mask
                if np.any(bank_avail):
                    avail = bank_avail
        else:
            # Strict stratum enforcement: NEVER fall back to `legal_counts >= 1`.
            # Allow reusing a lane only once it enters a brand-new physical hanchan (`fresh_hanchan`).
            avail = (mask & fresh_hanchan) if (qgen is not None) else (mask & (~used_lanes))

        cand = np.flatnonzero(avail)
        if (
            cand.size > 0
            and stratum == "s34_close"
            and tick < (max_ticks // 2)
            and max_ticks >= 256
        ):
            # Bernoulli thinning spreads S3/S4-close samples across S3..S4 instead of S3 tick 0.
            cand = cand[rng.random(cand.size) < 0.03]

        if cand.size > 0:
            need = n_roots - collected
            take_cap = min(need, max_per_tick) if tick < (max_ticks // 2) else need
            pick = (
                rng.choice(cand, size=take_cap, replace=False).astype(np.int32)
                if cand.size > take_cap
                else cand.astype(np.int32)
            )
            if not bool(np.all(mask[pick])):
                stratum_leaks += int(np.sum(~mask[pick]))
                raise AssertionError(f"Stratum leak detected for stratum={stratum!r}")
            pool.save_fork_snaps(0, np.ascontiguousarray(pick, dtype=np.int32), collected, tick)
            sl = slice(collected, collected + int(pick.size))
            root_tok[sl] = v[tok_key][pick]
            if root_ext is not None:
                root_ext[sl] = v["tok_ext_u16"][pick]
            if root_cf is not None:
                root_cf[sl] = v["cand_feat_u16"][pick]
            root_ev[sl], root_evl[sl] = v["events_u32"][pick], v["event_lens"][pick]
            root_dbk[sl], root_lc[sl], root_logits[sl] = (
                v["desc_bk"][pick],
                v["legal_counts"][pick],
                logits_np[pick],
            )
            if has_rkey:
                root_rounds[sl] = np.asarray(v["round_key"], dtype=np.int32)[pick] >> 8
            root_lanes[sl] = pick
            if qgen is not None:
                root_qgens[sl] = qgen[pick]
                if last_sampled_gen is not None:
                    last_sampled_gen[pick] = qgen[pick]
            used_lanes[pick] = True
            collected += int(pick.size)

        pool.step_and_encode(
            0,
            acts,
            encode_priv=False,
            auto_reset=True,
            skip_compact=True,
            stop_at_kyoku=False,
            compute_aivat=False,
            encode_belief=False,
        )
        if collected >= n_roots:
            break

    if collected < n_roots:
        raise RuntimeError(
            f"Only collected {collected}/{n_roots} roots for stratum={stratum!r} "
            f"within max_ticks={max_ticks} (strict stratum mask; no non-stratum fallback)"
        )
    out: dict[str, Any] = {
        "tok_pub": jnp.asarray(root_tok),
        "events_u32": jnp.asarray(root_ev),
        "event_lens": jnp.asarray(root_evl),
        "desc_bk": jnp.asarray(root_dbk),
        "legal_counts": jnp.asarray(root_lc),
        "root_logits_np": root_logits,
        "root_lc_np": root_lc,
        "root_rounds_np": root_rounds,
        "root_lanes_np": root_lanes,
        "root_qgens_np": root_qgens,
        "collect_ticks": int(ticks_used),
        "stratum_leaks": int(stratum_leaks),
        "snap_indices": np.arange(n_roots, dtype=np.int32),
    }
    if root_ext is not None:
        out["tok_ext"] = jnp.asarray(root_ext)
    if root_cf is not None:
        out["cand_feat"] = jnp.asarray(root_cf)
    return out


def _eval_half_batch(
    pool: Any | None,
    actor_params: ParamsDict,
    actor_cfg: V72ModelConfig,
    helpers: Mapping[str, Any],
    *,
    n_roots: int,
    stratum: str,
    seed: int,
    per_seat_draw_queues: bool,
    max_cont_steps: int,
    synthetic_smoke: bool,
    wave_idx: int = 0,
    last_sampled_gen: np.ndarray | None = None,
    max_collect_ticks: int = DEFAULT_MAX_COLLECT_TICKS,
) -> dict[str, Any]:
    """Evaluate paired `g_pair` and matched single-rollout `g_std` on identical roots."""
    rng = np.random.default_rng((int(seed) ^ 0x51A7F00D) & 0xFFFFFFFF)
    if synthetic_smoke:
        tok = rng.normal(0.0, 0.3, size=(n_roots, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32)
        ev = np.zeros((n_roots, actor_cfg.max_events), dtype=np.uint32)
        evl = np.ones((n_roots,), dtype=np.int32)
        dbk = np.full((n_roots, 32, 16), -1, dtype=np.int8)
        lc = rng.integers(2, 7, size=(n_roots,), dtype=np.int32)
        faces = np.zeros((n_roots, 32), dtype=np.int32)
        for i in range(n_roots):
            for k in range(int(lc[i])):
                face = (i * 5 + k * 3) % 34
                faces[i, k] = face
                dbk[i, k, 0], dbk[i, k, 1], dbk[i, k, 3], dbk[i, k, 7] = k, 1, face, face
                dbk[i, k, 4:7], dbk[i, k, 11:16] = 0, 0
        tok_j, ev_j, evl_j, dbk_j, lc_j = (
            jnp.asarray(tok, dtype=jnp.bfloat16),
            jnp.asarray(ev),
            jnp.asarray(evl),
            jnp.asarray(dbk),
            jnp.asarray(lc),
        )
        logits_j, ch_std_j = helpers["logits_and_sample"](
            actor_params,
            tok_j,
            None,
            ev_j,
            evl_j,
            dbk_j,
            None,
            lc_j,
            jax.random.PRNGKey(int(seed) & 0xFFFFFFFF),
        )
        roots: dict[str, Any] = {
            "tok_pub": tok_j,
            "events_u32": ev_j,
            "event_lens": evl_j,
            "desc_bk": dbk_j,
            "legal_counts": lc_j,
        }
        logits_np = np.asarray(logits_j, dtype=np.float64)
        act_std = np.asarray(ch_std_j, dtype=np.int32)
        probs = _softmax_legal_f64(logits_np, lc)
        act_a, act_b, z_ne, active = sample_distinct_action_pair_np(probs, lc, rng)

        # Identical marginal rank law for (act_a, act_b, act_std) with strong shared CRN shock.
        row_ar = np.arange(n_roots)
        edge_a = ((faces[row_ar, act_a] - 16.5) / 17.0) * 0.85
        edge_b = ((faces[row_ar, act_b] - 16.5) / 17.0) * 0.85
        edge_s = ((faces[row_ar, act_std] - 16.5) / 17.0) * 0.85
        w_sh = rng.normal(0.0, 1.0, size=(n_roots,))

        def _rank(sc: np.ndarray) -> np.ndarray:
            return np.where(
                sc >= 0.72, 0, np.where(sc >= 0.0, 1, np.where(sc >= -0.72, 2, 3))
            ).astype(np.int32)

        rank_a = _rank(w_sh + edge_a + rng.normal(0.0, 0.30, size=(n_roots,)))
        rank_b = _rank(w_sh + edge_b + rng.normal(0.0, 0.30, size=(n_roots,)))
        rank_std = _rank(w_sh + edge_s + rng.normal(0.0, 0.30, size=(n_roots,)))
        bd = {"uniform": 140, "south": 70, "s34_close": 34}[stratum]
        d_pair_arr = np.where(
            active, rng.integers(2 * (bd - 8), 2 * (bd + 9), size=(n_roots,)), 0
        ).astype(np.int32)
        d_std_arr = np.where(active, rng.integers(bd - 8, bd + 9, size=(n_roots,)), 0).astype(
            np.int32
        )
        pair_roll_s, std_roll_s = 0.0, 0.0
        root_rounds = np.full((n_roots,), -1, dtype=np.int32)
        root_lanes = np.arange(n_roots, dtype=np.int32)
        root_qgens = np.full((n_roots,), int(wave_idx), dtype=np.int64)
        collect_ticks = 0
        stratum_leaks = 0
    else:
        assert pool is not None
        roots = _collect_live_roots(
            pool,
            actor_params,
            helpers,
            n_roots=n_roots,
            stratum=stratum,
            seed=seed,
            max_ticks=max_collect_ticks,
            wave_idx=wave_idx,
            last_sampled_gen=last_sampled_gen,
        )
        root_rounds = np.asarray(roots["root_rounds_np"], dtype=np.int32)
        root_lanes = np.asarray(roots["root_lanes_np"], dtype=np.int32)
        root_qgens = np.asarray(roots["root_qgens_np"], dtype=np.int64)
        collect_ticks = int(roots["collect_ticks"])
        stratum_leaks = int(roots["stratum_leaks"])
        logits_np = np.asarray(roots["root_logits_np"], dtype=np.float64)
        lc = np.asarray(roots["root_lc_np"], dtype=np.int32)
        probs = _softmax_legal_f64(logits_np, lc)
        act_a, act_b, z_ne, active = sample_distinct_action_pair_np(probs, lc, rng)
        ch_std_j, _, _, _ = sample_gumbel_actions_dense_bk(
            jax.random.PRNGKey((int(seed) ^ 0x1234567) & 0xFFFFFFFF),
            jnp.asarray(logits_np, dtype=jnp.float32),
            None,
            jnp.asarray(lc, dtype=jnp.int32),
        )
        act_std = np.asarray(ch_std_j, dtype=np.int32)
        cont_seed = (int(seed) * 0x9E3779B97F4A7C15 + 17) & ((1 << 64) - 1)

        t0 = time.perf_counter()
        pair_res = rollout_paired_continuations_tpu(
            pool,
            actor_params,
            actor_cfg,
            roots["snap_indices"],
            act_a,
            act_b,
            dst_cohort=1,
            pair_seed_base=cont_seed,
            active_mask=active,
            per_seat_draw_queues=per_seat_draw_queues,
            rng_key=jax.random.PRNGKey((int(seed) ^ 0xA5A5A5A5) & 0xFFFFFFFF),
            max_steps=max_cont_steps,
            step_fn=helpers["pair_step"],
        )
        pair_roll_s = time.perf_counter() - t0
        rank_a, rank_b = pair_res.rank_a, pair_res.rank_b
        d_pair_arr = pair_res.cont_dec_a + pair_res.cont_dec_b

        t1 = time.perf_counter()
        rank_std, d_std_arr, _ = rollout_single_continuations_tpu(
            pool,
            actor_params,
            actor_cfg,
            roots["snap_indices"],
            act_std,
            dst_cohort=1,
            seed_base=cont_seed,
            active_mask=active,
            per_seat_draw_queues=per_seat_draw_queues,
            rng_key=jax.random.PRNGKey((int(seed) ^ 0x5A5A5A5A) & 0xFFFFFFFF),
            max_steps=max_cont_steps,
            step_fn=helpers["std_step"],
        )
        std_roll_s = time.perf_counter() - t1

    _, du_f, du_t, du_a = placement_contrast_components(rank_a, rank_b)
    _, u_f, u_t, u_a = placement_utility_components(rank_std)
    base_b = {
        k: roots[k] for k in ("tok_pub", "events_u32", "event_lens", "desc_bk", "legal_counts")
    }
    for opt_k in ("tok_ext", "cand_feat"):
        if opt_k in roots:
            base_b[opt_k] = roots[opt_k]

    tp0 = time.perf_counter()
    g_pair = helpers["pair_grads"](
        actor_params,
        {
            **base_b,
            "act_a": jnp.asarray(act_a),
            "act_b": jnp.asarray(act_b),
            "z_ne": jnp.asarray(z_ne),
            "active_mask": jnp.asarray(active),
        },
        jnp.asarray(du_f),
        jnp.asarray(du_t),
        jnp.asarray(du_a),
    )
    jax.block_until_ready(g_pair)
    pair_s = pair_roll_s + (time.perf_counter() - tp0)

    ts0 = time.perf_counter()
    g_std = helpers["std_grads"](
        actor_params,
        {**base_b, "act_std": jnp.asarray(act_std), "active_mask": jnp.asarray(active)},
        jnp.asarray(u_f),
        jnp.asarray(u_t),
        jnp.asarray(u_a),
    )
    jax.block_until_ready(g_std)
    std_s = std_roll_s + (time.perf_counter() - ts0)

    return {
        "g_pair": g_pair,
        "g_std": g_std,
        "pair_s": pair_s,
        "std_s": std_s,
        "z_ne": z_ne,
        "active": active,
        "rank_a": rank_a,
        "rank_b": rank_b,
        "d_pair_arr": d_pair_arr,
        "d_std_arr": d_std_arr,
        "root_rounds": root_rounds,
        "root_lanes": root_lanes,
        "root_qgens": root_qgens,
        "collect_ticks": collect_ticks,
        "stratum_leaks": stratum_leaks,
    }


def _round_hist_dict(rounds: np.ndarray) -> dict[str, int]:
    """Build compact round histogram (`E1..S4`, `W+`) from integer `round_idx >= 0`."""
    hist = dict.fromkeys(_ROUND_LABELS, 0)
    valid = rounds[rounds >= 0]
    for r in valid.tolist():
        hist[_ROUND_LABELS[min(int(r), len(_ROUND_LABELS) - 1)]] += 1
    return hist


def _comp_waves(store: Mapping[str, list[np.ndarray]], comp: str) -> list[np.ndarray]:
    """Return wave vectors for `comp`, computing `total = first + top2 + avoid4` on the fly."""
    if comp != "total":
        return store[comp]
    return [
        store["first"][k] + store["top2"][k] + store["avoid4"][k]
        for k in range(len(store["first"]))
    ]


def run_diagnostic(
    *,
    actor_params: ParamsDict,
    actor_cfg: V72ModelConfig,
    stratum: str = "uniform",
    pairs_per_wave: int = 128,
    waves: int = 16,
    per_seat_draw_queues: bool = True,
    seed: int = 20261227,
    tables_dir: str = "",
    cpu_threads: int = 16,
    max_cont_steps: int = 2048,
    synthetic_smoke: bool = False,
    burn_in_ticks: int = DEFAULT_BURN_IN_TICKS,
    wave_decorr_ticks: int = DEFAULT_WAVE_DECORR_TICKS,
    max_collect_ticks: int = DEFAULT_MAX_COLLECT_TICKS,
    kernel_backend: str = "auto",
) -> dict[str, Any]:
    """Run paired split-batch §18.4 kill-gate diagnostic across Total / First / Top-2 / Avoid4."""
    if stratum not in STRATA:
        raise ValueError(f"Unknown stratum {stratum!r}; valid={STRATA}")
    if waves < 2:
        raise ValueError(f"waves must be >= 2 for split-batch zero-bias test, got {waves}")
    half_pairs = max(1, int(pairs_per_wave) // 2)
    train_ops, rollout_ops, eff_backend = _resolve_kernel_ops(
        actor_cfg, kernel_backend=kernel_backend, synthetic_smoke=synthetic_smoke
    )
    helpers = _make_actor_helpers(actor_cfg, train_ops=train_ops, rollout_ops=rollout_ops)

    pool_a: Any = None
    pool_b: Any = None
    eff_burn_in = 0 if synthetic_smoke else max(0, int(burn_in_ticks))
    eff_decorr = 0 if synthetic_smoke else max(0, int(wave_decorr_ticks))
    last_gen_a: np.ndarray | None = None
    last_gen_b: np.ndarray | None = None
    decorr_key_a = jax.random.PRNGKey((int(seed) + 7919) & 0xFFFFFFFF)
    decorr_key_b = jax.random.PRNGKey((int(seed) + 15838) & 0xFFFFFFFF)

    if not synthetic_smoke:
        try:
            import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Live TPU diagnostic requires compiled `_mahcu_tpu_ext`; pass `--synthetic-smoke`."
            ) from exc
        actor_params = jax.device_put(actor_params)
        tdir = tables_dir or str(_REPO_ROOT / "mahcu" / "assets")
        bc = max(2 * half_pairs, 64)
        pkw: dict[str, Any] = {
            "privq_factorization_a": False,
            "crn_group": 1,
            "fork_per_seat_draw_queues": bool(per_seat_draw_queues),
            "enable_aivat_vr2": False,
            "wire_version": int(actor_cfg.wire_version),
        }
        pool_a = mext.MahCuTpuPool(tdir, bc, 2, int(cpu_threads), int(seed), 0, 16, **pkw)
        pool_b = mext.MahCuTpuPool(tdir, bc, 2, int(cpu_threads), int(seed) + 104729, 1, 16, **pkw)
        pool_a.reset_cohort(0, False, True, False)
        pool_b.reset_cohort(0, False, True, False)
        last_gen_a = np.full((bc,), -1, dtype=np.int64)
        last_gen_b = np.full((bc,), -1, dtype=np.int64)

    # Untimed explicit warmup of all rollout & gradient JITs so Wave 0 has zero XLA compile noise.
    warmup_s = _warmup_jits(
        pool=pool_a,
        actor_params=actor_params,
        actor_cfg=actor_cfg,
        helpers=helpers,
        half_pairs=half_pairs,
        synthetic_smoke=synthetic_smoke,
    )

    burn_in_s = 0.0
    if (not synthetic_smoke) and eff_burn_in > 0:
        t_bi = time.perf_counter()
        decorr_key_a = _advance_cohort0(
            pool_a,
            actor_params,
            helpers,
            n_ticks=eff_burn_in,
            key=decorr_key_a,
            stagger_reset=True,
            stagger_seed=int(seed) + 31337,
        )
        decorr_key_b = _advance_cohort0(
            pool_b,
            actor_params,
            helpers,
            n_ticks=eff_burn_in,
            key=decorr_key_b,
            stagger_reset=True,
            stagger_seed=int(seed) + 62674,
        )
        burn_in_s = float(time.perf_counter() - t_bi)

    param_keys = sorted(actor_params)
    _, _, param_slices = flatten_params_f64(actor_params, param_keys)
    w_out_slice = param_slices.get("scorer.w_out")

    # Store only base components (`first`, `top2`, `avoid4`) and form `total` on the fly (25% RAM saved).
    gp_a: dict[str, list[np.ndarray]] = {c: [] for c in _BASE_COMPONENTS}
    gp_b: dict[str, list[np.ndarray]] = {c: [] for c in _BASE_COMPONENTS}
    gs_a: dict[str, list[np.ndarray]] = {c: [] for c in _BASE_COMPONENTS}
    gs_b: dict[str, list[np.ndarray]] = {c: [] for c in _BASE_COMPONENTS}
    pair_secs, std_secs, wave_xdec, wave_sdec = [], [], [], []
    all_z, all_act, all_ra, all_rb, all_dp, all_ds = [], [], [], [], [], []
    all_rounds: list[np.ndarray] = []
    hanchan_ids: list[tuple[int, int, int]] = []
    collect_ticks_list: list[int] = []
    total_stratum_leaks = 0
    decorr_s = 0.0

    for w_idx in range(int(waves)):
        if (not synthetic_smoke) and w_idx > 0 and eff_decorr > 0:
            t_dc = time.perf_counter()
            decorr_key_a = _advance_cohort0(
                pool_a,
                actor_params,
                helpers,
                n_ticks=eff_decorr,
                key=decorr_key_a,
                stagger_reset=False,
            )
            decorr_key_b = _advance_cohort0(
                pool_b,
                actor_params,
                helpers,
                n_ticks=eff_decorr,
                key=decorr_key_b,
                stagger_reset=False,
            )
            decorr_s += float(time.perf_counter() - t_dc)

        hb_a = _eval_half_batch(
            pool_a,
            actor_params,
            actor_cfg,
            helpers,
            n_roots=half_pairs,
            stratum=stratum,
            seed=seed + 2 * w_idx,
            per_seat_draw_queues=per_seat_draw_queues,
            max_cont_steps=max_cont_steps,
            synthetic_smoke=synthetic_smoke,
            wave_idx=w_idx,
            last_sampled_gen=last_gen_a,
            max_collect_ticks=max_collect_ticks,
        )
        hb_b = _eval_half_batch(
            pool_b,
            actor_params,
            actor_cfg,
            helpers,
            n_roots=half_pairs,
            stratum=stratum,
            seed=seed + 2 * w_idx + 1,
            per_seat_draw_queues=per_seat_draw_queues,
            max_cont_steps=max_cont_steps,
            synthetic_smoke=synthetic_smoke,
            wave_idx=w_idx,
            last_sampled_gen=last_gen_b,
            max_collect_ticks=max_collect_ticks,
        )
        for comp in _BASE_COMPONENTS:
            gp_a[comp].append(flatten_params_f64(hb_a["g_pair"][comp], param_keys)[0])
            gp_b[comp].append(flatten_params_f64(hb_b["g_pair"][comp], param_keys)[0])
            gs_a[comp].append(flatten_params_f64(hb_a["g_std"][comp], param_keys)[0])
            gs_b[comp].append(flatten_params_f64(hb_b["g_std"][comp], param_keys)[0])
        pair_secs.append(float(hb_a["pair_s"] + hb_b["pair_s"]))
        std_secs.append(float(hb_a["std_s"] + hb_b["std_s"]))
        wave_xdec.append(float(np.sum(hb_a["d_pair_arr"]) + np.sum(hb_b["d_pair_arr"])))
        wave_sdec.append(float(np.sum(hb_a["d_std_arr"]) + np.sum(hb_b["d_std_arr"])))
        for p_idx, hb in enumerate((hb_a, hb_b)):
            all_z.append(hb["z_ne"])
            all_act.append(hb["active"])
            all_ra.append(hb["rank_a"])
            all_rb.append(hb["rank_b"])
            all_dp.append(hb["d_pair_arr"])
            all_ds.append(hb["d_std_arr"])
            all_rounds.append(hb["root_rounds"])
            collect_ticks_list.append(int(hb["collect_ticks"]))
            total_stratum_leaks += int(hb["stratum_leaks"])
            for ln, qg in zip(hb["root_lanes"].tolist(), hb["root_qgens"].tolist()):
                hanchan_ids.append((p_idx, int(ln), int(qg)))

    rounds_cat = np.concatenate(all_rounds, axis=0).astype(np.int32)
    valid_rounds = rounds_cat[rounds_cat >= 0]
    total_roots = int(rounds_cat.size)
    unique_hanchans = len(set(hanchan_ids))
    shared_hanchan_roots = int(total_roots - unique_hanchans)
    mean_round = float(np.mean(valid_rounds)) if valid_rounds.size > 0 else 0.0
    east_frac = float(np.mean(valid_rounds < 4)) if valid_rounds.size > 0 else 0.0
    south_frac = float(np.mean(valid_rounds >= 4)) if valid_rounds.size > 0 else 0.0
    s34_frac = float(np.mean(valid_rounds >= 6)) if valid_rounds.size > 0 else 0.0
    if stratum == "south" and valid_rounds.size > 0:
        total_stratum_leaks = max(total_stratum_leaks, int(np.sum(valid_rounds < 4)))
    elif stratum == "s34_close" and valid_rounds.size > 0:
        total_stratum_leaks = max(total_stratum_leaks, int(np.sum(valid_rounds < 6)))
    round_hist = _round_hist_dict(rounds_cat)

    z_cat = np.concatenate(all_z, axis=0).astype(np.float64)
    act_cat = np.concatenate(all_act, axis=0).astype(np.bool_)
    ra_act = np.concatenate(all_ra, axis=0)[act_cat]
    rb_act = np.concatenate(all_rb, axis=0)[act_cat]
    dp_act = np.concatenate(all_dp, axis=0).astype(np.float64)[act_cat]
    ds_act = np.concatenate(all_ds, axis=0).astype(np.float64)[act_cat]

    e_z_ne = float(np.mean(z_cat)) if z_cat.size > 0 else 0.0
    d_pair_mean = float(np.mean(dp_act)) if dp_act.size > 0 else 0.0
    d_std_mean = float(np.mean(ds_act)) if ds_act.size > 0 else 0.0
    mean_wave_xdec = max(float(np.mean(wave_xdec)), 1.0)
    mean_wave_sdec = max(float(np.mean(wave_sdec)), 1.0)

    ua = placement_utility_components(ra_act, dtype=np.float64)
    ub = placement_utility_components(rb_act, dtype=np.float64)
    comp_y = dict(zip(PLACEMENT_COMPONENTS, zip(ua, ub)))
    l_a, l_b = (ra_act == 3).astype(np.float64), (rb_act == 3).astype(np.float64)
    p_l_diff = float(np.mean(l_a != l_b)) if l_a.size > 0 else 0.0
    corr_l = _safe_pearson_corr(l_a, l_b)

    components_out: dict[str, Any] = {}
    for c_idx, comp in enumerate(PLACEMENT_COMPONENTS):
        gpa_c = _comp_waves(gp_a, comp)
        gpb_c = _comp_waves(gp_b, comp)
        gsa_c = _comp_waves(gs_a, comp)
        gsb_c = _comp_waves(gs_b, comp)
        snr_p = compute_split_batch_snr(gpa_c, gpb_c, pair_secs)
        snr_s = compute_split_batch_snr(gsa_c, gsb_c, std_secs)
        s_means = [0.5 * (gsa_c[k] + gsb_c[k]) for k in range(int(waves))]
        p_means = [0.5 * (gpa_c[k] + gpb_c[k]) for k in range(int(waves))]
        pooled_waves = [0.5 * (p_means[k] + s_means[k]) for k in range(int(waves))]
        zb = compute_paired_zero_bias_test(
            [p_means[k] - s_means[k] for k in range(int(waves))],
            np.mean(np.stack(s_means, axis=0), axis=0),
            w_out_slice,
            base_waves=pooled_waves,
            seed=seed + 101 + c_idx,
        )
        ya, yb = comp_y[comp]
        snr_xdec = snr_p["snr_b"] / mean_wave_xdec
        snr_sdec = snr_s["snr_b"] / mean_wave_sdec
        xdec_ratio: float | None = (
            float(snr_xdec / snr_sdec) if snr_sdec > 0.0 else (None if snr_xdec > 0.0 else 0.0)
        )
        esnr_ratio: float | None = (
            float(snr_p["esnr_per_s"] / snr_s["esnr_per_s"])
            if snr_s["esnr_per_s"] > 0.0
            else (None if snr_p["esnr_per_s"] > 0.0 else 0.0)
        )
        components_out[comp] = {
            "p_contrast": float(np.mean(ya != yb)) if ya.size > 0 else 0.0,
            "corr_pair": _safe_pearson_corr(ya, yb),
            "pair": snr_p,
            "std": snr_s,
            "snr_per_extra_dec": float(snr_xdec),
            "snr_per_dec_std": float(snr_sdec),
            "snr_per_extra_dec_ratio": xdec_ratio,
            "esnr_ratio": esnr_ratio,
            "zero_bias": zb,
        }

    def _comp_eff_pass(c_rep: Mapping[str, Any]) -> bool:
        er = c_rep["esnr_ratio"]
        xr = c_rep["snr_per_extra_dec_ratio"]
        sp = c_rep["pair"]
        if sp["snr_b"] <= 0.0:
            return False
        if er is None or xr is None:
            return bool(sp["rho"] > 2.0 * max(sp["rho_se"], 1.0e-6))
        return bool((er >= MIN_ESNR_PROMOTE_RATIO) and (xr >= 1.0))

    zb_all = all(bool(components_out[c]["zero_bias"]["passed"]) for c in PLACEMENT_COMPONENTS)
    coupling = bool(
        (e_z_ne >= MIN_Z_NE_MEAN)
        and (p_l_diff >= MIN_L_CONTRAST_RATE)
        and (corr_l >= MIN_L_CORR_PROMOTE)
    )
    tc, ac = components_out["total"], components_out["avoid4"]
    tot_eff = _comp_eff_pass(tc)
    tot_no_reg = (tc["esnr_ratio"] is None) or (float(tc["esnr_ratio"]) >= 0.95)
    a4_eff = bool(_comp_eff_pass(ac) and tot_no_reg)
    verdict = "PROMOTE" if (zb_all and coupling and (tot_eff or a4_eff)) else "KILL"

    return {
        "stratum": stratum,
        "waves": int(waves),
        "pairs_per_wave": int(2 * half_pairs),
        "per_seat_draw_queues": bool(per_seat_draw_queues),
        "synthetic_smoke": bool(synthetic_smoke),
        "kernel_backend": eff_backend,
        "warmup_s": float(warmup_s),
        "burn_in_ticks": int(eff_burn_in),
        "wave_decorr_ticks": int(eff_decorr),
        "root_sampling": {
            "total_roots": total_roots,
            "mean_round": mean_round,
            "round_hist": round_hist,
            "east_frac": east_frac,
            "south_frac": south_frac,
            "s34_frac": s34_frac,
            "stratum_leak_count": int(total_stratum_leaks),
            "unique_hanchans": int(unique_hanchans),
            "shared_hanchan_roots": int(shared_hanchan_roots),
            "collect_ticks_mean": (
                float(np.mean(collect_ticks_list)) if collect_ticks_list else 0.0
            ),
            "burn_in_s": float(burn_in_s),
            "decorr_s": float(decorr_s),
        },
        "summary": {
            "e_z_ne": e_z_ne,
            "active_frac": float(np.mean(act_cat)) if act_cat.size > 0 else 0.0,
            "p_l_diff": p_l_diff,
            "corr_l": corr_l,
            "d_pair": d_pair_mean,
            "d_std": d_std_mean,
            "mean_wave_extra_dec": mean_wave_xdec,
            "mean_wave_std_dec": mean_wave_sdec,
        },
        "components": components_out,
        "gates": {
            "zero_bias_all_pass": zb_all,
            "coupling_pass": coupling,
            "total_efficiency_pass": tot_eff,
            "avoid4_efficiency_pass": a4_eff,
            "verdict": verdict,
        },
        "verdict": verdict,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Build standalone CLI parser for the §18.4 Paired Placement PG kill-gate diagnostic."""
    p = argparse.ArgumentParser(
        description="TPU §18.4 Kill-Gate Diagnostic: Distinct-Action Paired Placement PG vs g_std"
    )
    p.add_argument("--actor-ckpt", type=str, default="", help="Frozen actor safetensors path")
    p.add_argument("--preset", type=str, default="auto", help="Model preset or 'auto'")
    p.add_argument("--tables-dir", type=str, default="", help="Path to mahcu/assets tables dir")
    p.add_argument("--stratum", type=str, choices=STRATA, default="uniform", help="Root stratum")
    p.add_argument("--pairs-per-wave", type=int, default=128, help="Total root pairs per wave")
    p.add_argument("--waves", type=int, default=16, help="Paired split-batch waves K (>= 2)")
    p.add_argument(
        "--per-seat-draw-queues",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable call-resilient per-seat draw queues on CRN paired continuations",
    )
    p.add_argument("--seed", type=int, default=20261227, help="Base RNG seed")
    p.add_argument("--cpu-threads", type=int, default=16, help="Host CPU threads for MahCuTpuPool")
    p.add_argument(
        "--max-cont-steps", type=int, default=2048, help="Max continuation ticks/rollout"
    )
    p.add_argument(
        "--burn-in-ticks",
        type=int,
        default=DEFAULT_BURN_IN_TICKS,
        help="Staggered on-policy startup burn-in ticks across E1..S4 (live pool only)",
    )
    p.add_argument(
        "--wave-decorr-ticks",
        type=int,
        default=DEFAULT_WAVE_DECORR_TICKS,
        help="Inter-wave decorrelation ticks between consecutive waves (live pool only)",
    )
    p.add_argument(
        "--max-collect-ticks",
        type=int,
        default=DEFAULT_MAX_COLLECT_TICKS,
        help="Max strict-stratum root collection ticks per half-batch",
    )
    p.add_argument(
        "--kernel-backend",
        type=str,
        choices=("auto", "xla", "tier15", "tier2"),
        default="auto",
        help="TPU kernel backend ('auto' uses tier2 Pallas on TPU, xla on CPU)",
    )
    p.add_argument("--json-out", type=str, default="", help="Optional JSON report output path")
    p.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run fast pure-CPU synthetic zero-bias smoke without native C++ pool",
    )
    return p


def _print_report(rep: Mapping[str, Any]) -> None:
    s = rep["summary"]
    rs = rep.get("root_sampling", {})
    print(
        f"[paired_pg_diag] stratum={rep['stratum']} waves={rep['waves']} "
        f"pairs/wave={rep['pairs_per_wave']} psq={rep['per_seat_draw_queues']} "
        f"backend={rep.get('kernel_backend', 'xla')} warmup={rep.get('warmup_s', 0.0):.2f}s "
        f"E[Z_ne]={s['e_z_ne']:.4f} P(L_a!=L_b)={s['p_l_diff']:.4f} "
        f"Corr(L_a,L_b)={s['corr_l']:.4f} D_pair={s['d_pair']:.1f} (D_std={s['d_std']:.1f})",
        flush=True,
    )
    if rs:
        rh = rs.get("round_hist", {})
        rh_str = " ".join(f"{k}:{rh.get(k, 0)}" for k in _ROUND_LABELS if rh.get(k, 0) > 0)
        print(
            f"[paired_pg_diag] roots mean_round={rs.get('mean_round', 0.0):.2f} "
            f"E/S/S34={rs.get('east_frac', 0.0):.2f}/{rs.get('south_frac', 0.0):.2f}/"
            f"{rs.get('s34_frac', 0.0):.2f} leaks={rs.get('stratum_leak_count', 0)} "
            f"shared_hanchans={rs.get('shared_hanchan_roots', 0)}/{rs.get('total_roots', 0)} "
            f"burn_in={rs.get('burn_in_s', 0.0):.2f}s decorr={rs.get('decorr_s', 0.0):.2f}s"
            + (f" hist=[{rh_str}]" if rh_str else ""),
            flush=True,
        )
    print(
        f"{'comp':<7} {'P(d!=0)':>7} {'Corr':>6} {'rho_p':>7} {'SNR_p':>7} "
        f"{'SNR/xDec':>10} {'eSNR/s_p':>9} {'eSNR/s_s':>9} {'eSNR_r':>7} "
        f"{'max|z|':>7} {'chi2':>6} {'ZB':>4}",
        flush=True,
    )
    for comp in PLACEMENT_COMPONENTS:
        c = rep["components"][comp]
        zb = c["zero_bias"]
        er_str = f"{c['esnr_ratio']:>7.3f}" if c["esnr_ratio"] is not None else f"{'>std=0':>7}"
        print(
            f"{comp:<7} {c['p_contrast']:>7.4f} {c['corr_pair']:>6.3f} "
            f"{c['pair']['rho']:>7.4f} {c['pair']['snr_b']:>7.3f} "
            f"{c['snr_per_extra_dec']:>10.3e} {c['pair']['esnr_per_s']:>9.3f} "
            f"{c['std']['esnr_per_s']:>9.3f} {er_str} "
            f"{zb['max_abs_z']:>7.2f} {zb['chi2_ratio']:>6.2f} "
            f"{'OK' if zb['passed'] else 'FAIL':>4}",
            flush=True,
        )
    g = rep["gates"]
    print(
        f"[paired_pg_diag] VERDICT={rep['verdict']} "
        f"(zb_all={g['zero_bias_all_pass']}, coupling={g['coupling_pass']}, "
        f"tot_eff={g['total_efficiency_pass']}, a4_eff={g['avoid4_efficiency_pass']})",
        flush=True,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.synthetic_smoke:
        actor_cfg = V72ModelConfig(
            preset="tiny_pg",
            width=64,
            depth=1,
            heads=1,
            ff_dim=128,
            is_priv_qcritic=False,
            enable_event_gru=False,
            enable_attn_res=False,
        )
        actor_params = init_model_params(actor_cfg, seed=int(args.seed))
    else:
        if not args.actor_ckpt:
            raise ValueError("--actor-ckpt is required unless --synthetic-smoke is set")
        from safetensors import safe_open as st_safe_open

        with st_safe_open(args.actor_ckpt, framework="numpy") as sf:
            keys = list(sf.keys())
            shapes = {k: tuple(sf.get_slice(k).get_shape()) for k in keys}
            meta = dict(sf.metadata() or {})
        actor_cfg = infer_model_cfg_from_ckpt(
            keys, shapes, preset=str(args.preset), is_priv_qcritic=False, metadata=meta
        )
        actor_params = load_safetensors_params(args.actor_ckpt, actor_cfg)

    report = run_diagnostic(
        actor_params=actor_params,
        actor_cfg=actor_cfg,
        stratum=str(args.stratum),
        pairs_per_wave=int(args.pairs_per_wave),
        waves=int(args.waves),
        per_seat_draw_queues=bool(args.per_seat_draw_queues),
        seed=int(args.seed),
        tables_dir=str(args.tables_dir),
        cpu_threads=int(args.cpu_threads),
        max_cont_steps=int(args.max_cont_steps),
        synthetic_smoke=bool(args.synthetic_smoke),
        burn_in_ticks=int(args.burn_in_ticks),
        wave_decorr_ticks=int(args.wave_decorr_ticks),
        max_collect_ticks=int(args.max_collect_ticks),
        kernel_backend=str(args.kernel_backend),
    )
    _print_report(report)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
