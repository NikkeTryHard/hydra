from __future__ import annotations

from typing import Literal, overload

import jax
import jax.numpy as jnp
from jax import lax

from .primitives import _NEG_INF_MASK, _masked_log_softmax_probs, _valid_mask


def purify_hard_topk_support(
    sigma_star: jax.Array,
    q_completed: jax.Array,
    legal_counts: jax.Array,
    *,
    top_k: int = 3,
    min_prob: float = 0.05,
) -> jax.Array:
    """True hard top-`k` Obscuro test-time support purification.

    Retains at most `top_k` legal actions per state (always keeping `argmax(sigma_star)` plus
    any additional action within the top-`k` whose probability is `>= min_prob`) and renormalizes
    cleanly onto the legal simplex. Falls back to `softmax(q_completed)` if `sigma_star` is zero.
    """
    k_max = int(sigma_star.shape[-1])
    lc = legal_counts.astype(jnp.int32)
    valid = _valid_mask(lc, k_max)
    sig = jnp.where(valid, jnp.maximum(sigma_star.astype(jnp.float32), 0.0), 0.0)
    q_f = jnp.where(valid, q_completed.astype(jnp.float32), jnp.float32(_NEG_INF_MASK))
    has_valid = jnp.any(valid, axis=-1, keepdims=True)
    has_sig = jnp.sum(sig, axis=-1, keepdims=True) > 1.0e-30
    _, q_soft = _masked_log_softmax_probs(q_f, valid)
    base_p = jnp.where(has_sig, sig, q_soft)
    if int(top_k) <= 0:
        z0 = jnp.sum(base_p, axis=-1, keepdims=True)
        return jnp.where(has_valid & (z0 > 1.0e-30), base_p / jnp.maximum(z0, 1.0e-30), 0.0)

    k_eff = max(1, min(int(top_k), k_max))
    rank_score = jnp.where(valid, base_p, jnp.float32(-1.0))
    _, top_idx = lax.top_k(rank_score, k_eff)
    best_idx = top_idx[..., 0]
    is_best = jax.nn.one_hot(best_idx, k_max, dtype=jnp.bool_) & valid
    in_topk = jnp.any(jax.nn.one_hot(top_idx, k_max, dtype=jnp.bool_), axis=-2) & valid
    keep = valid & (is_best | (in_topk & (base_p >= jnp.float32(min_prob))))
    kept = jnp.where(keep, base_p, 0.0)
    z = jnp.sum(kept, axis=-1, keepdims=True)
    fallback = jax.nn.one_hot(best_idx, k_max, dtype=jnp.float32)
    return jnp.where(
        has_valid,
        jnp.where(z > 1.0e-30, kept / jnp.maximum(z, 1.0e-30), fallback),
        0.0,
    )


def grpd_advantage_gate(
    per_row: jax.Array,
    grpd_adv: jax.Array,
    *,
    adv_thresh: float = 0.0,
    neg_scale: float = 0.0,
    smooth_temp: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    """GRPD advantage-sign gate scaling per-row OPD loss by `stop_gradient(grpd_adv)`.

    Rows with `grpd_adv > adv_thresh` keep weight `1.0`; rows with `grpd_adv <= adv_thresh`
    are attenuated down to `neg_scale` (hard step when `smooth_temp <= 0`, else smooth sigmoid).
    Returns `(gated_per_row, gate_weights)`.
    """
    adv = lax.stop_gradient(grpd_adv.astype(jnp.float32))
    ns = jnp.float32(min(max(float(neg_scale), 0.0), 1.0))
    shifted = adv - jnp.float32(adv_thresh)
    if float(smooth_temp) > 0.0:
        gate = ns + (jnp.float32(1.0) - ns) * jax.nn.sigmoid(shifted / jnp.float32(smooth_temp))
    else:
        gate = jnp.where(shifted > 0.0, jnp.float32(1.0), ns)
    gate = jnp.where(jnp.isfinite(adv), gate, ns)
    return per_row * gate, gate


@overload
def opd_skew_kl_per_row(
    actor_logits: jax.Array,
    sigma_star: jax.Array,
    legal_counts: jax.Array,
    *,
    alpha: float = 0.10,
    srkl_weight: float = 0.85,
    skl_weight: float = 0.15,
    clip_log_ratio: float = 3.0,
    ts_override_fkl: bool = False,
    ts_pi_thresh: float = 0.15,
    return_disc: Literal[False] = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]: ...


@overload
def opd_skew_kl_per_row(
    actor_logits: jax.Array,
    sigma_star: jax.Array,
    legal_counts: jax.Array,
    *,
    alpha: float = 0.10,
    srkl_weight: float = 0.85,
    skl_weight: float = 0.15,
    clip_log_ratio: float = 3.0,
    ts_override_fkl: bool = False,
    ts_pi_thresh: float = 0.15,
    return_disc: Literal[True],
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]: ...


def opd_skew_kl_per_row(
    actor_logits: jax.Array,
    sigma_star: jax.Array,
    legal_counts: jax.Array,
    *,
    alpha: float = 0.10,
    srkl_weight: float = 0.85,
    skl_weight: float = 0.15,
    clip_log_ratio: float = 3.0,
    ts_override_fkl: bool = False,
    ts_pi_thresh: float = 0.15,
    return_disc: bool = False,
) -> (
    tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
    | tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
):
    """Per-row analytical `srkl_w * SRKL(alpha) + skl_w * SKL(alpha)` for `[B, K]` dense logits.

    When `ts_override_fkl=True`, rows where search discovers a low-probability action
    (`tgt_t1 != act_t1` and `q[row, tgt_t1] < ts_pi_thresh`) are routed to clipped forward KL
    `1.0 * KL(p || q)` so reverse-KL vanishing gradients cannot stall discovery revival.
    Returns `(per_row, srkl_row, skl_row, row_ok, act_t1, tgt_t1)` (plus `is_disc_f32` when
    `return_disc=True`) with `stop_gradient(sigma_star)` and 100% NaN-safe finite masking on
    padded invalid action slots.
    """
    lc = legal_counts.astype(jnp.int32)
    valid = _valid_mask(lc, actor_logits.shape[-1])
    masked_lg = jnp.where(valid, actor_logits.astype(jnp.float32), jnp.float32(_NEG_INF_MASK))
    log_q = jnp.where(valid, jax.nn.log_softmax(masked_lg, axis=-1), 0.0)
    q = jnp.where(valid, jax.nn.softmax(masked_lg, axis=-1), 0.0)

    p_raw = lax.stop_gradient(
        jnp.where(valid, jnp.maximum(sigma_star.astype(jnp.float32), 0.0), 0.0)
    )
    p_sum = jnp.sum(p_raw, axis=-1, keepdims=True)
    row_ok = (lc >= 1) & (p_sum[:, 0] > 1.0e-30)
    p = jnp.where(valid & row_ok[:, None], p_raw / jnp.maximum(p_sum, 1.0e-30), 0.0)

    a_f, c_lim = jnp.float32(alpha), jnp.float32(clip_log_ratio)
    m_rev = (jnp.float32(1.0) - a_f) * p + a_f * q
    m_rev_s = jnp.where(valid, jnp.maximum(m_rev, 1.0e-30), 1.0)
    lr_rev = jnp.clip(log_q - jnp.where(valid, jnp.log(m_rev_s), 0.0), -c_lim, c_lim)
    srkl_row = jnp.sum(jnp.where(valid, q * lr_rev, 0.0), axis=-1)

    p_pos = valid & (p > 0.0)
    m_fwd = a_f * p + (jnp.float32(1.0) - a_f) * q
    log_p_s = jnp.log(jnp.where(p_pos, p, 1.0))
    log_mf_s = jnp.log(jnp.where(p_pos, jnp.maximum(m_fwd, 1.0e-30), 1.0))
    skl_row = jnp.sum(jnp.where(p_pos, p * jnp.clip(log_p_s - log_mf_s, -c_lim, c_lim), 0.0), -1)
    per_row = jnp.float32(srkl_weight) * srkl_row + jnp.float32(skl_weight) * skl_row

    act_t1 = jnp.argmax(masked_lg, axis=-1).astype(jnp.int32)
    tgt_t1 = jnp.argmax(jnp.where(valid, p, -1.0), axis=-1).astype(jnp.int32)

    if ts_override_fkl:
        # TS-OPD discovery override: route low-prob discovered overrides to clipped forward KL
        # with straight-through log-ratio gradient (exact bounded `q - p` grad, preventing
        # sign-inverted clip-dead gradients when `q[tgt_t1] < p[tgt_t1] * exp(-c_lim)`).
        q_at_tgt = lax.stop_gradient(jnp.take_along_axis(q, tgt_t1[..., None], axis=-1)[..., 0])
        is_disc = row_ok & (tgt_t1 != act_t1) & (q_at_tgt < jnp.float32(ts_pi_thresh))
        lr_fwd_raw = jnp.where(p_pos, log_p_s - log_q, 0.0)
        lr_fwd = lr_fwd_raw + lax.stop_gradient(jnp.clip(lr_fwd_raw, -c_lim, c_lim) - lr_fwd_raw)
        fkl_row = jnp.sum(jnp.where(p_pos, p * lr_fwd, 0.0), axis=-1)
        per_row = jnp.where(is_disc, fkl_row, per_row)
        is_disc_f32 = is_disc.astype(jnp.float32)
    else:
        is_disc_f32 = jnp.zeros_like(per_row, dtype=jnp.float32)
    if return_disc:
        return per_row, srkl_row, skl_row, row_ok, act_t1, tgt_t1, is_disc_f32
    return per_row, srkl_row, skl_row, row_ok, act_t1, tgt_t1


def opd_skew_kl_loss(
    actor_logits: jax.Array,
    sigma_star: jax.Array,
    legal_counts: jax.Array,
    sample_weights: jax.Array | None = None,
    *,
    alpha: float = 0.10,
    srkl_weight: float = 0.85,
    skl_weight: float = 0.15,
    clip_log_ratio: float = 3.0,
    prior_logits: jax.Array | None = None,
    delta_jensen: jax.Array | None = None,
    gamma_purif: jax.Array | None = None,
    ts_override_fkl: bool = False,
    ts_pi_thresh: float = 0.15,
    grpd_adv: jax.Array | None = None,
    grpd_adv_thresh: float = 0.0,
    grpd_neg_scale: float = 0.0,
    grpd_smooth_temp: float = 0.0,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Full-support 32-action analytical `0.85 SRKL(0.10) + 0.15 SKL(0.10)` OPD loss.

    Applies Reopold `clip(log_ratio, -3.0, +3.0)`, stops gradient on `sigma_star`, and stays
    100% NaN-safe on padded invalid slots via finite `-1e30` masked logits. Optionally enables
    TS-OPD discovery forward-KL routing (`ts_override_fkl`) and GRPD advantage gating (`grpd_adv`).
    """
    lc = legal_counts.astype(jnp.int32)
    valid = _valid_mask(lc, actor_logits.shape[-1])
    per_row, srkl_row, skl_row, row_ok, act_t1, tgt_t1, is_disc_f32 = opd_skew_kl_per_row(
        actor_logits,
        sigma_star,
        lc,
        alpha=alpha,
        srkl_weight=srkl_weight,
        skl_weight=skl_weight,
        clip_log_ratio=clip_log_ratio,
        ts_override_fkl=ts_override_fkl,
        ts_pi_thresh=ts_pi_thresh,
        return_disc=True,
    )
    adv_gate: jax.Array | None = None
    if grpd_adv is not None:
        per_row, adv_gate = grpd_advantage_gate(
            per_row,
            grpd_adv,
            adv_thresh=grpd_adv_thresh,
            neg_scale=grpd_neg_scale,
            smooth_temp=grpd_smooth_temp,
        )

    w = (
        row_ok.astype(jnp.float32)
        if sample_weights is None
        else jnp.where(row_ok, jnp.maximum(sample_weights.astype(jnp.float32), 0.0), 0.0)
    )
    w_sum = jnp.sum(w)
    inv_w = jnp.where(w_sum > 0.0, 1.0 / jnp.maximum(w_sum, 1.0e-30), 0.0)
    loss = jnp.sum(w * per_row) * inv_w

    if prior_logits is None:
        pri_t1 = act_t1
    else:
        pri_m = jnp.where(valid, prior_logits.astype(jnp.float32), _NEG_INF_MASK)
        pri_t1 = jnp.argmax(pri_m, axis=-1).astype(jnp.int32)
    j_mean = (
        jnp.sum(w * delta_jensen.astype(jnp.float32)) * inv_w
        if delta_jensen is not None
        else jnp.float32(0.0)
    )
    g_mean = (
        jnp.sum(w * gamma_purif.astype(jnp.float32)) * inv_w
        if gamma_purif is not None
        else jnp.float32(1.0)
    )
    telemetry = {
        "opd_kl_rev": jnp.sum(w * srkl_row) * inv_w,
        "opd_kl_fwd": jnp.sum(w * skl_row) * inv_w,
        "opd_top1_overlap": jnp.sum(w * (act_t1 == tgt_t1).astype(jnp.float32)) * inv_w,
        "opd_override_rate": jnp.sum(w * (pri_t1 != tgt_t1).astype(jnp.float32)) * inv_w,
        "opd_jensen_gap": j_mean,
        "opd_purif_gamma": g_mean,
        "opd_active_weight": w_sum,
    }
    if ts_override_fkl:
        telemetry["opd_ts_fkl_rate"] = jnp.sum(w * is_disc_f32) * inv_w
    if adv_gate is not None:
        telemetry["opd_grpd_gate_mean"] = jnp.sum(w * adv_gate) * inv_w
    return loss, telemetry


def opd_override_calibration_slope(
    pred_q_gain: jax.Array,
    realized_gain: jax.Array,
    override_mask: jax.Array | None = None,
    *,
    min_samples: int = 2,
) -> jax.Array:
    """Holdout OLS calibration slope of realized gain on predicted Q gain (`> 0.45` guard)."""
    x, y = (
        pred_q_gain.astype(jnp.float32).reshape(-1),
        realized_gain.astype(jnp.float32).reshape(-1),
    )
    m = jnp.isfinite(x) & jnp.isfinite(y)
    if override_mask is not None:
        m = m & (override_mask.reshape(-1) > 0)
    n = jnp.sum(m.astype(jnp.float32))
    xm, ym = jnp.where(m, x, 0.0), jnp.where(m, y, 0.0)
    inv_n = 1.0 / jnp.maximum(n, 1.0)
    dx, dy = (
        jnp.where(m, xm - jnp.sum(xm) * inv_n, 0.0),
        jnp.where(m, ym - jnp.sum(ym) * inv_n, 0.0),
    )
    var_x, cov_xy, xx, xy = jnp.sum(dx * dx), jnp.sum(dx * dy), jnp.sum(xm * xm), jnp.sum(xm * ym)
    slope = jnp.where(
        var_x > 1.0e-10,
        cov_xy / jnp.maximum(var_x, 1.0e-12),
        jnp.where(xx > 1.0e-10, xy / jnp.maximum(xx, 1.0e-12), 0.0),
    )
    return jnp.where(n >= jnp.float32(min_samples), slope, jnp.float32(0.0))
