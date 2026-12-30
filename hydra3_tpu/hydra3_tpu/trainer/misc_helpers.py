"""Miscellaneous packing, aggregation, and scheduling helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..config import (
    CAND_FEAT_COLS_V73,
    PRIV_EXTRA_COLS,
    TOK_EXT_COLS_V73,
    V72RlConfig,
)
from ..kernels.stem_pack_3g_packed_vmem import (
    TOK_META_ROWS as _TOK_META_ROWS,
)
from ..optim import (
    OptState,
    generation_schedule,
    scheduled_kl_ema_beta,
)
from .packets import CohortPacket


def madow_systematic_pps(
    scores: np.ndarray,
    costs: np.ndarray,
    target_n: int,
    unif_frac: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Cost-aware Madow (1949) systematic PPS sampling with exact Horvitz-Thompson IPW weights.

    Solves `sum_i ((1 - tau) * clip(eta * u_i / sqrt(c_i), 0, 1) + tau * (P / M)) == P` via
    bisection on CPU (< 0.05 ms), draws an exact fixed-size `P` subset without replacement in
    random permutation order so each element `i` has exact marginal inclusion probability `pi_i`,
    and returns `(selected_indices [P] int32, ipw_weights [P] float32)` with normalized
    Horvitz-Thompson IPW weights `(P / M) / pi_i` (capped automatically at `1 / tau` for `tau > 0`).
    """
    u = np.asarray(scores, dtype=np.float64).reshape(-1)
    M = int(u.shape[0])
    P = int(target_n)
    if P <= 0 or M <= 0:
        return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.float32)
    if P >= M:
        return np.arange(M, dtype=np.int32), np.ones((M,), dtype=np.float32)

    c = np.maximum(np.asarray(costs, dtype=np.float64).reshape(-1), 1.0e-6)
    u_clean = np.maximum(np.nan_to_num(u, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    tau = float(np.clip(unif_frac, 0.0, 1.0))
    p_unif = float(P) / float(M)

    if tau >= 1.0 - 1.0e-12:
        pi = np.full((M,), p_unif, dtype=np.float64)
    else:
        # Strictly positive floor guarantees sum_i clip(eta * a_i, 0, 1) spans [0, M] >= P
        u_mean = float(np.mean(u_clean))
        eps_u = max(1.0e-8 * u_mean, 1.0e-12) if u_mean > 0.0 else 1.0
        a = (u_clean + eps_u) / np.sqrt(c)
        sum_a = float(np.sum(a))
        if sum_a <= 0.0 or not np.isfinite(sum_a):
            pi = np.full((M,), p_unif, dtype=np.float64)
        else:
            lo = float(P) / sum_a
            hi = lo
            while float(np.sum(np.minimum(hi * a, 1.0))) < float(P):
                hi *= 2.0
                if hi > 1.0e30:
                    break
            for _ in range(32):
                mid = 0.5 * (lo + hi)
                if float(np.sum(np.minimum(mid * a, 1.0))) < float(P):
                    lo = mid
                else:
                    hi = mid
            eta = 0.5 * (lo + hi)
            pi_prio = np.clip(eta * a, 0.0, 1.0)
            pi = (1.0 - tau) * pi_prio + tau * p_unif

    # Random-order Madow systematic PPS draw of exact fixed size P
    perm = rng.permutation(M)
    p_perm = pi[perm].copy()
    p_sum = float(np.sum(p_perm))
    if abs(p_sum - float(P)) > 0.0:
        diff = float(P) - p_sum
        if diff > 0.0:
            slack = np.maximum(1.0 - p_perm, 0.0)
            s_tot = float(np.sum(slack))
            if s_tot > 0.0:
                p_perm = p_perm + diff * (slack / s_tot)
        else:
            slack = np.maximum(p_perm - tau * p_unif, 0.0)
            s_tot = float(np.sum(slack))
            if s_tot > 0.0:
                p_perm = p_perm + diff * (slack / s_tot)
    cdf = np.cumsum(p_perm)
    cdf[-1] = float(P)
    u0 = float(rng.random())
    probes = u0 + np.arange(P, dtype=np.float64)
    pos = np.minimum(np.searchsorted(cdf, probes, side="right"), M - 1)
    sel = perm[pos].astype(np.int32)
    pi_sel = np.maximum(p_perm[pos], 1.0e-12)
    ipw = (p_unif / pi_sel).astype(np.float32)
    return sel, ipw


def _pack_k_packets(
    pkt_k: CohortPacket,  # leading [K, Bc, ...] or [K, M, ...]
    ch_flat_k: jax.Array,  # [K, Bc] i32
    Bc: int,
) -> tuple[CohortPacket, jax.Array]:
    K = ch_flat_k.shape[0]
    M = pkt_k.desc_compact.shape[1]
    k_ar = jnp.arange(K, dtype=jnp.int32)

    gid_k = pkt_k.cand_game_id.astype(jnp.int32)
    gid_packed = jnp.where(gid_k < Bc, gid_k + k_ar[:, None] * Bc, K * Bc).reshape(K * M)
    offs_packed = (pkt_k.cand_offsets.astype(jnp.int32) + k_ar[:, None] * M).reshape(K * Bc)
    ch_packed = (ch_flat_k.astype(jnp.int32) + k_ar[:, None] * M).reshape(K * Bc)

    packed = CohortPacket(
        tok_pub_pad128_u16=pkt_k.tok_pub_pad128_u16.reshape(K * Bc, 39, 128),
        priv_extra_u16=pkt_k.priv_extra_u16.reshape(K * Bc, 39, PRIV_EXTRA_COLS),
        events_u32=pkt_k.events_u32.reshape(K * Bc, pkt_k.events_u32.shape[-1]),
        event_lens=pkt_k.event_lens.reshape(K * Bc),
        desc_bk=pkt_k.desc_bk.reshape(K * Bc, 32, 16),
        desc_compact=pkt_k.desc_compact.reshape(K * M, 16),
        cand_game_id=gid_packed,
        cand_offsets=offs_packed,
        legal_counts=pkt_k.legal_counts.reshape(K * Bc),
        b1_cd1_u8=pkt_k.b1_cd1_u8.reshape(K * Bc, 4, 37),
        b2_wait_u32=pkt_k.b2_wait_u32.reshape(K * Bc, 3, 2),
        b2_danger_u32=pkt_k.b2_danger_u32.reshape(K * Bc, 3, 2),
        actor_seat=pkt_k.actor_seat.reshape(K * Bc),
        tok_ext_u16=(
            pkt_k.tok_ext_u16.reshape(K * Bc, 39, TOK_EXT_COLS_V73)
            if pkt_k.tok_ext_u16 is not None
            else None
        ),
        cand_feat_u16=(
            pkt_k.cand_feat_u16.reshape(K * Bc, 32, CAND_FEAT_COLS_V73)
            if pkt_k.cand_feat_u16 is not None
            else None
        ),
    )
    return packed, ch_packed


def _extract_cert_top_mask(
    flags: Any,
    desc_bk: jax.Array,
    legal_counts: jax.Array,
    tok_pub_128: jax.Array,
) -> jax.Array:
    """Return `[B, 32]` bool CertTop mask (accepts `[B, 39, C]` unpacked or `[B, 5, C]` packed `tok_meta`)."""
    ct = getattr(flags, "cert_top_mask", None)
    if ct is not None:
        return ct
    lc = legal_counts.astype(jnp.int32)
    valid = jnp.arange(desc_bk.shape[-2], dtype=jnp.int32)[None, :] < lc[:, None]
    tok_f = (
        lax.bitcast_convert_type(tok_pub_128, jnp.bfloat16).astype(jnp.float32)
        if tok_pub_128.dtype == jnp.uint16
        else tok_pub_128.astype(jnp.float32)
    )
    kind = desc_bk[:, :, 1].astype(jnp.int32)
    match_row = 4 if int(tok_f.shape[-2]) == _TOK_META_ROWS else 38
    is_ct = tok_f[:, match_row, 115] > 0.5
    return valid & ((kind == 9) | (kind == 10)) & is_ct[:, None] & (lc[:, None] >= 2)


def _kl_ema_for_gen(
    gen: int,
    rl_cfg: V72RlConfig,
    *,
    sched: Mapping[str, float | bool | int] | None = None,
) -> float:
    """Return scheduled KL-anchor weight alpha(gen) via `optim.generation_schedule`.

    Delegates directly to `optim.generation_schedule` / `optim.scheduled_kl_ema_beta`
    so every caller shares a single source of truth for `kl_ema_g0`, legacy power-law,
    cosine, and kickstarting suppression schedules.
    """
    if sched is None:
        return float(generation_schedule(gen, rl_cfg)["kl_ema_beta"])
    if ("kl_ema_beta" in sched) and not (
        float(getattr(rl_cfg, "kl_ema_g0", 0.0)) > 0.0
        and float(getattr(rl_cfg, "kl_ema_power", 0.0)) > 0.0
    ):
        return float(sched["kl_ema_beta"])
    return scheduled_kl_ema_beta(
        rl_cfg,
        rl_gen=int(sched["rl_gen"]),
        critic_only=bool(sched.get("critic_only", False)),
        kickstart_beta=float(sched.get("kickstart_beta", 0.0)),
    )


def _kl_cov_needs_ema(rl_cfg: V72RlConfig) -> bool:
    """Return True iff opt-in KL-Cov guard is active in ``ema`` reference mode."""
    return bool(
        float(getattr(rl_cfg, "kl_cov_frac", 0.0)) > 0.0
        and float(getattr(rl_cfg, "kl_cov_coef", 0.0)) > 0.0
        and str(getattr(rl_cfg, "kl_cov_mode", "clip_cov")).strip().lower() == "ema"
    )


def _needs_actor_ema_sweep(
    rl_cfg: V72RlConfig,
    *,
    has_opd: bool = False,
    sched_kl_ema_beta: float | None = None,
    critic_only: bool = False,
) -> bool:
    """Return True iff the rollout sweep must compute ``ema_all`` log-probs."""
    if critic_only:
        return False
    return bool(
        (sched_kl_ema_beta is not None and float(sched_kl_ema_beta) > 0.0)
        or float(rl_cfg.kl_ema_beta) > 0.0
        or (float(rl_cfg.kl_ema_end) > 0.0 and float(getattr(rl_cfg, "kl_ema_power", 0.0)) <= 0.0)
        or (bool(has_opd) and float(rl_cfg.opd_beta_eq) > 0.0)
        or _kl_cov_needs_ema(rl_cfg)
    )


def _actor_minibatch_group_indices(
    n_grp_total: int,
    num_minibatches: int,
    *,
    seed: int,
    gen: int,
    epoch: int,
) -> list[np.ndarray]:
    """Return `num_minibatches` disjoint `int32[n_grp_mb]` slices over `[0, n_grp_total)`.

    When `num_minibatches > 1`, deterministically Fisher-Yates shuffles all
    `(cohort, time_block)` groups per `(gen, epoch)` so every minibatch mixes cohorts
    and time blocks evenly; when `num_minibatches == 1`, returns identity order.
    """
    n_grp_mb = n_grp_total // num_minibatches
    if num_minibatches <= 1:
        return [np.arange(n_grp_total, dtype=np.int32)]
    perm = (
        np.random.default_rng(int(seed) + int(gen) * 0x9E3779B1 + int(epoch))
        .permutation(n_grp_total)
        .astype(np.int32)
    )
    return [
        np.ascontiguousarray(perm[mb * n_grp_mb : (mb + 1) * n_grp_mb])
        for mb in range(num_minibatches)
    ]


def _aggregate_actor_aux_host(
    step_dicts: list[dict[str, float]],
    *,
    ppo_epochs: int,
    num_minibatches: int,
) -> dict[str, float]:
    """Average per-minibatch actor aux scalars on host with zero extra TPU dispatches."""
    if not step_dicts:
        return {}
    if len(step_dicts) == 1:
        return dict(step_dicts[0])

    n_steps = float(len(step_dicts))
    n_mb = max(1, int(num_minibatches))
    n_ep_eff = (
        float(max(1, len(step_dicts) // n_mb))
        if (len(step_dicts) % n_mb == 0)
        else float(max(1, int(ppo_epochs)))
    )
    opd_cal_keys = ("opd_cal_n", "opd_cal_sx", "opd_cal_sy", "opd_cal_sxx", "opd_cal_sxy")
    opd_weighted_keys = {
        "loss_opd",
        "opd_kl_rev",
        "opd_kl_fwd",
        "opd_top1_overlap",
        "opd_override_rate",
        "opd_jensen_gap",
        "opd_purif_gamma",
        "opd_ts_fkl_rate",
    }
    mb_sum_ep_mean_keys = {
        "opd_active_rows",
        "opd_active_weight",
        "opd_g_opd_sq",
        "opd_g_pg_sq",
        "ks_g_ks_sq",
        "ks_g_pg_sq",
    }
    keys = list(step_dicts[0].keys())
    has_opd_w = ("opd_active_rows" in step_dicts[0]) or ("opd_active_weight" in step_dicts[0])
    opd_w_list: list[float] = []
    opd_w_sum = 0.0
    if has_opd_w:
        for d in step_dicts:
            r_v = max(float(d.get("opd_active_rows", 0.0)), 0.0)
            w_v = max(float(d.get("opd_active_weight", r_v)), 0.0)
            w_eff = (w_v if w_v > 0.0 else r_v) if r_v > 0.0 else 0.0
            opd_w_list.append(w_eff)
        opd_w_sum = sum(opd_w_list)

    out: dict[str, float] = {}
    for k in keys:
        if k in opd_cal_keys:
            out[k] = float(sum(float(d[k]) for d in step_dicts[:n_mb] if k in d))
        elif k in mb_sum_ep_mean_keys:
            out[k] = float(sum(float(d[k]) for d in step_dicts if k in d) / n_ep_eff)
        elif has_opd_w and (k in opd_weighted_keys) and opd_w_sum > 0.0:
            out[k] = float(
                sum(w_i * float(d[k]) for w_i, d in zip(opd_w_list, step_dicts, strict=True))
                / opd_w_sum
            )
        else:
            out[k] = float(sum(float(d[k]) for d in step_dicts if k in d) / n_steps)

    if ("opd_g_opd_sq" in out) and ("opd_g_pg_sq" in out):
        g_opd_rms = math.sqrt(max(out["opd_g_opd_sq"], 0.0))
        g_pg_rms = math.sqrt(max(out["opd_g_pg_sq"], 0.0))
        out["opd_grad_ratio"] = (
            float(g_opd_rms / max(g_pg_rms, 1.0e-12)) if opd_w_sum > 0.0 else 0.0
        )
    if ("ks_g_ks_sq" in out) and ("ks_g_pg_sq" in out):
        g_ks_rms = math.sqrt(max(out["ks_g_ks_sq"], 0.0))
        g_pg_rms_ks = math.sqrt(max(out["ks_g_pg_sq"], 0.0))
        out["ks_grad_ratio"] = (
            float(g_ks_rms / max(g_pg_rms_ks, 1.0e-12)) if g_ks_rms > 0.0 else 0.0
        )
    return out


def _reset_opt_first_moments(opt_state: OptState) -> OptState:
    """Zero actor first-moment momentum buffers (`adam_m`, `muon_m`) on periodic KL-ref reset.

    Per ProRL section 3.2, zeroing first moments while preserving second moments (`adam_v`),
    `step`, `hyperball_r`, and `gpa_z` prevents post-reset momentum overshoot when the KL
    anchor gradient drops to zero. Works safely for both AdamW and Muon/Pion hybrid states.
    """

    def _zero_same_device(x: jax.Array) -> jax.Array:
        return jax.device_put(jnp.zeros(x.shape, dtype=x.dtype), x.sharding)

    return opt_state._replace(
        muon_m=jax.tree.map(_zero_same_device, opt_state.muon_m),
        adam_m=jax.tree.map(_zero_same_device, opt_state.adam_m),
    )


def _project_v4_constant_sum(
    rp4: jax.Array,
    u4_vec: jax.Array,
    u4_seat_b44: jax.Array | None = None,
) -> jax.Array:
    """Project 4-seat expected utilities onto the exact constant-sum hyperplane sum_s V_s == sum(u4).

    Applies `v4 - (mean(v4, axis=-1, keepdims=True) - mean(u4))` to `[B, 4, 4]` rank
    probabilities. Under multi-utility (`u4_seat_b44` provided), guards the projection
    strictly to homogeneous-payoff rows where all 4 seats share the same payoff vector.
    """
    rp4_f = rp4.astype(jnp.float32)
    if u4_seat_b44 is not None:
        u4_s_f = u4_seat_b44.astype(jnp.float32)
        v4 = jnp.sum(rp4_f * u4_s_f, axis=-1)
        mean_u4 = jnp.mean(u4_s_f[:, 0, :], axis=-1, keepdims=True)
        v4_proj = v4 - (jnp.mean(v4, axis=-1, keepdims=True) - mean_u4)
        uniform_u4 = jnp.all(u4_s_f == u4_s_f[:, 0:1, :], axis=(1, 2))
        return jnp.where(uniform_u4[:, None], v4_proj, v4)
    u4_f = u4_vec.astype(jnp.float32)
    v4 = jnp.sum(rp4_f * u4_f[None, None, :], axis=-1)
    return v4 - (jnp.mean(v4, axis=-1, keepdims=True) - jnp.mean(u4_f))


def eval_ema_warmup_beta(target_beta: float, steps: int) -> float:
    """Standard EMA warmup ramp: `min(target_beta, (steps + 1) / (steps + 10))`."""
    b = float(target_beta)
    if b <= 0.0:
        return 0.0
    s = max(0, int(steps))
    return min(b, float(s + 1) / float(s + 10))
