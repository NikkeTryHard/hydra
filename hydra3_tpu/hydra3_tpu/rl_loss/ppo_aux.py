"""Bit-exact Hydra3 v7.2 RL losses, Semi-MDP GAE/Q-Boosting, and static-shape segment ops.

Matches all_actions_qpriv.cu, v72_rl_ops.cu, v72_model_bwd.cu, v72_heads.cu,
and v8_simbav2_hlgauss.cu.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax import lax


def _classify_decisions(
    desc_i8: jax.Array, cand_game_id: jax.Array, batch_size: int
) -> tuple[jax.Array, jax.Array]:
    """Classify per-state win_legal & 4-cat action type (v72_rl_ops.cu:116-135, 179-192)."""
    B = batch_size
    g = cand_game_id.astype(jnp.int32)
    valid = g < B
    kind = desc_i8[:, 1].astype(jnp.int32)

    is_win = (valid & ((kind == 9) | (kind == 10))).astype(jnp.int32)  # Ron=9, Tsumo=10
    is_riichi = (valid & (kind == 3)).astype(jnp.int32)  # RiichiDiscard=3
    is_meld = (valid & (kind >= 4) & (kind <= 8)).astype(jnp.int32)  # Chi..Kakan=4..8
    is_disc = (valid & ((kind == 1) | (kind == 2))).astype(jnp.int32)  # Discard=1, Tsumogiri=2

    has_win = jax.ops.segment_sum(is_win, g, num_segments=B + 1)[:B] > 0
    has_riichi = jax.ops.segment_sum(is_riichi, g, num_segments=B + 1)[:B] > 0
    has_meld = jax.ops.segment_sum(is_meld, g, num_segments=B + 1)[:B] > 0
    has_disc = jax.ops.segment_sum(is_disc, g, num_segments=B + 1)[:B] > 0

    cat = jnp.where(has_riichi, 1, jnp.where(has_meld, 2, jnp.where(has_disc, 0, 3)))
    return has_win, cat


def _eval_ppo_surr(
    ratio: jax.Array,
    ratio_clip: jax.Array,
    x: jax.Array,
    dual_clip: float,
) -> tuple[jax.Array, jax.Array]:
    """Exact dual_clip-matched PPO/DR surrogate and active-gradient indicator (all_actions_qpriv.cu)."""
    surr_u = ratio * x
    surr_c = ratio_clip * x
    min_uc = jnp.minimum(surr_u, surr_c)
    if dual_clip > 1.0:
        floor_v = dual_clip * x
        eff = jnp.where(x < 0.0, jnp.maximum(min_uc, floor_v), min_uc)
        grad_on = jnp.where(x < 0.0, (min_uc >= floor_v) & (surr_u <= surr_c), surr_u <= surr_c)
    else:
        eff = min_uc
        grad_on = surr_u <= surr_c
    return eff, grad_on


def _eval_hbspo_surr(
    r: jax.Array,
    x: jax.Array,
    eps_lo: jax.Array | float,
    eps_hi: jax.Array | float,
    r_max: jax.Array | float = 2.0,
) -> jax.Array:
    """D2 coupled asymmetric Huber-bounded SPO surrogate (`h_BSPO_v2`, Wave-3 #2 P0 fix).

    Uses a C^1 logarithmic ratio compression above `r_max`:
      `r_tilde(r) = r` for `r <= r_max`, `r_max * (1 + ln(r / r_max))` for `r > r_max`
    so `r * dr_tilde/dr = min(r, r_max)` smoothly for all `r in (0, inf)` with zero `r = r_max` cliff
    and non-vanishing restoring pullback for runaway ratios (`r = 50.0`).
    Asymmetric Huber thresholds (`h_same = 1.5 * eps` on the improvement side `sign(u) == sign(x)`,
    `h_opp = 0.5 * eps` on the opposing side) bound `|d_surr / d_logp| <= 1.5 * r_max * |x| = 3|x|`
    (at `r_max = 2.0`) on BOTH `x > 0` and `x < 0`, while matching REINFORCE/PPO identically at `r = 1`.
    """
    r_f = jnp.maximum(r.astype(jnp.float32), jnp.float32(0.0))
    x_f = x.astype(jnp.float32)
    rm = jnp.maximum(jnp.asarray(r_max, dtype=jnp.float32), jnp.float32(1.0 + 1.0e-6))
    r_hi_safe = jnp.where(r_f > rm, r_f, rm)
    r_tilde = jnp.where(r_f > rm, rm * (jnp.float32(1.0) + jnp.log(r_hi_safe / rm)), r_f)
    u = r_tilde - jnp.float32(1.0)

    eps_lo_f = jnp.asarray(eps_lo, dtype=jnp.float32)
    eps_hi_f = jnp.asarray(eps_hi, dtype=jnp.float32)
    is_pos = x_f >= 0.0
    eps = jnp.maximum(jnp.where(is_pos, eps_hi_f, eps_lo_f), jnp.float32(1.0e-6))
    h_same = jnp.float32(1.5) * eps
    h_opp = jnp.float32(0.5) * eps
    d_pos = jnp.where(is_pos, h_same, h_opp)
    d_neg = jnp.where(is_pos, h_opp, h_same)

    huber_u = jnp.where(
        u > d_pos,
        d_pos * (u - jnp.float32(0.5) * d_pos),
        jnp.where(
            u < -d_neg,
            d_neg * (-u - jnp.float32(0.5) * d_neg),
            jnp.float32(0.5) * u * u,
        ),
    )
    return r_tilde * x_f - (jnp.abs(x_f) / eps) * huber_u


def _huber_loss(diff: jax.Array, delta: float) -> jax.Array:
    abs_d = jnp.abs(diff)
    return jnp.where(abs_d <= delta, 0.5 * diff * diff, delta * (abs_d - 0.5 * delta))


def _bce_elem_with_logits(x: jax.Array, y: jax.Array, pos_weight: float = 1.0) -> jax.Array:
    x_f = x.astype(jnp.float32)
    y_f = y.astype(jnp.float32)
    pw = float(pos_weight)
    if abs(pw - 1.0) <= 1.0e-7:
        return jax.nn.softplus(x_f) - x_f * y_f
    return (jnp.float32(pw) * y_f) * jax.nn.softplus(-x_f) + (
        jnp.float32(1.0) - y_f
    ) * jax.nn.softplus(x_f)


def reading_target_aux_loss(
    opp_seat_out: jax.Array,  # [B, 3, 8] f32
    tile_dpts_out: jax.Array,  # [B, 34, 3] f32
    priv_extra_bf16: jax.Array,  # [B, 39, 16] bf16 or u16
    hero_mask: jax.Array,  # [B] bool or f32
    *,
    huber_delta: float = 0.25,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Actor ReadingTarget auxiliary loss decoded directly from `priv_extra_bf16` `[B, 39, 16]`.

    Matches `mahcu_tpu_wire.hpp:2200-2263`:
      - Opp rows `35..37`: tenpai BCE (col 2), 4-class shanten CE (col 0 * 7 -> 0..3),
        dama-tenpai BCE (col 10), opp dora+red Huber (col 11), opp non-furiten live waits Huber (col 12).
      - Tile rows `0..33`: 4x danger-weighted max-dora-wait Huber (col 12, danger=col 11),
        4x pos-weighted any-riichi-wait BCE (col 13), 4x pos-weighted any-dama-wait BCE (col 14).
    """
    priv = lax.stop_gradient(
        lax.bitcast_convert_type(priv_extra_bf16, jnp.bfloat16).astype(jnp.float32)
        if priv_extra_bf16.dtype == jnp.uint16
        else priv_extra_bf16.astype(jnp.float32)
    )
    w = jnp.maximum(hero_mask.astype(jnp.float32), 0.0)
    w_tot = jnp.sum(w)
    inv_w = jnp.where(w_tot > 0.0, 1.0 / jnp.maximum(w_tot, 1.0e-30), 0.0)

    opp_out = opp_seat_out.astype(jnp.float32)
    priv_opp = priv[:, 35:38, :]
    tenpai_tgt = (priv_opp[:, :, 2] > 0.5).astype(jnp.float32)
    l_tenpai = (
        jnp.sum(_bce_elem_with_logits(opp_out[:, :, 0], tenpai_tgt) * w[:, None])
        * inv_w
        * jnp.float32(1.0 / 3.0)
    )

    shanten_int = jnp.clip(jnp.rint(priv_opp[:, :, 0] * 7.0).astype(jnp.int32), 0, 3)
    sh_oh = jax.nn.one_hot(shanten_int, 4, dtype=jnp.float32)
    sh_logp = jax.nn.log_softmax(opp_out[:, :, 1:5], axis=-1)
    sh_ce = -jnp.sum(sh_oh * sh_logp, axis=-1)
    l_shanten = jnp.sum(sh_ce * w[:, None]) * inv_w * jnp.float32(1.0 / 3.0)

    dama_tenpai_tgt = (priv_opp[:, :, 10] > 0.5).astype(jnp.float32)
    l_dama_tenpai = (
        jnp.sum(_bce_elem_with_logits(opp_out[:, :, 5], dama_tenpai_tgt) * w[:, None])
        * inv_w
        * jnp.float32(1.0 / 3.0)
    )

    opp_dora_tgt = priv_opp[:, :, 11]
    l_opp_dora = (
        jnp.sum(_huber_loss(opp_out[:, :, 6] - opp_dora_tgt, huber_delta) * w[:, None])
        * inv_w
        * jnp.float32(1.0 / 3.0)
    )

    opp_live_w_tgt = priv_opp[:, :, 12]
    l_opp_live_w = (
        jnp.sum(_huber_loss(opp_out[:, :, 7] - opp_live_w_tgt, huber_delta) * w[:, None])
        * inv_w
        * jnp.float32(1.0 / 3.0)
    )

    tile_out = tile_dpts_out.astype(jnp.float32)
    priv_tile = priv[:, 0:34, :]
    w_dpts = jnp.where(priv_tile[:, :, 11] > 0.5, jnp.float32(4.0), jnp.float32(1.0))
    max_dora_wait_tgt = priv_tile[:, :, 12]
    l_dpts_huber = (
        jnp.sum(
            _huber_loss(tile_out[:, :, 0] - max_dora_wait_tgt, huber_delta) * w_dpts * w[:, None]
        )
        * inv_w
        * jnp.float32(1.0 / 34.0)
    )

    any_rii_wait_tgt = (priv_tile[:, :, 13] > 0.5).astype(jnp.float32)
    l_rii_wait = (
        jnp.sum(
            _bce_elem_with_logits(tile_out[:, :, 1], any_rii_wait_tgt, pos_weight=4.0) * w[:, None]
        )
        * inv_w
        * jnp.float32(1.0 / 34.0)
    )

    any_dama_wait_tgt = (priv_tile[:, :, 14] > 0.5).astype(jnp.float32)
    l_dama_wait = (
        jnp.sum(
            _bce_elem_with_logits(tile_out[:, :, 2], any_dama_wait_tgt, pos_weight=4.0) * w[:, None]
        )
        * inv_w
        * jnp.float32(1.0 / 34.0)
    )

    total_reading_loss = jnp.float32(1.0 / 8.0) * (
        jnp.float32(1.0) * l_tenpai
        + jnp.float32(0.25) * l_shanten
        + jnp.float32(1.0) * l_dama_tenpai
        + jnp.float32(2.0) * l_opp_dora
        + jnp.float32(2.0) * l_opp_live_w
        + jnp.float32(4.0) * l_dpts_huber
        + jnp.float32(0.5) * l_rii_wait
        + jnp.float32(0.5) * l_dama_wait
    )
    aux = {
        "loss_reading": total_reading_loss,
        "reading_tenpai_bce": l_tenpai,
        "reading_shanten_ce": l_shanten,
        "reading_dama_tenpai_bce": l_dama_tenpai,
        "reading_dpts_huber": l_dpts_huber,
        "reading_rii_wait_bce": l_rii_wait,
    }
    return total_reading_loss, aux


def privq_tql_attn_entropy_loss(
    mean_ent_by_layer: jax.Array,  # [D] f32 normalized attention entropy H^l / ln(39)
    target: float = 0.45,
    start_layer: int = 2,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """TQL per-layer PrivQ attention-entropy floor penalty (arXiv:2602.01439v1).

    Penalizes `mean(relu(target - mean_ent_by_layer[start_layer:]) ** 2)` and logs per-layer
    scalars `privq_attn_ent_l0..l{D-1}` plus `loss_privq_tql_ent`.
    """
    ent_f = mean_ent_by_layer.astype(jnp.float32).reshape(-1)
    n_layers = int(ent_f.shape[0])
    s_idx = min(max(int(start_layer), 0), n_layers)
    if s_idx < n_layers:
        deficit = jax.nn.relu(jnp.float32(target) - ent_f[s_idx:])
        l_tql = jnp.mean(deficit * deficit)
    else:
        l_tql = jnp.float32(0.0)
    aux: dict[str, jax.Array] = {f"privq_attn_ent_l{i}": ent_f[i] for i in range(n_layers)}
    aux["loss_privq_tql_ent"] = l_tql
    return l_tql, aux


def _conditional_riichi_dama_fkl_dense(
    logits_bk: jax.Array,  # [B, 32] f32
    valid_bk: jax.Array,  # [B, 32] bool
    kind_bk: jax.Array,  # [B, 32] i32
    face_bk: jax.Array,  # [B, 32] i32
    decl_rii_bk: jax.Array,  # [B, 32] i32
    has_win: jax.Array,  # [B] bool
    p_dama_target: float,
    *,
    dama_yaku_live_34: jax.Array | None = None,  # [B, 34] f32 from tokens_bf16[:, 0:34, 112]
    one_sided: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Conditional log-space binary Tenpai-Dama-vs-Riichi FKL (exact 0.0 grad on junk folds & wins)."""
    s_r = valid_bk & ((kind_bk == 3) | (decl_rii_bk > 0))
    matches_riichi_face = jnp.any(
        s_r[:, None, :] & (face_bk[:, None, :] >= 0) & (face_bk[:, :, None] == face_bk[:, None, :]),
        axis=-1,
    )
    s_d = valid_bk & ((kind_bk == 1) | (kind_bk == 2)) & (decl_rii_bk == 0) & matches_riichi_face
    if one_sided and (dama_yaku_live_34 is not None):
        face_clip = jnp.clip(face_bk, 0, 33)
        b_ar = jnp.arange(logits_bk.shape[0], dtype=jnp.int32)[:, None]
        has_dama_yaku = (face_bk >= 0) & (
            dama_yaku_live_34.astype(jnp.float32)[b_ar, face_clip] >= jnp.float32(0.5)
        )
        s_r = s_r & has_dama_yaku
        s_d = s_d & has_dama_yaku
    rd_active = (~has_win) & jnp.any(s_r, axis=-1) & jnp.any(s_d, axis=-1)
    z = logits_bk.astype(jnp.float32)

    def _masked_lse(mask: jax.Array) -> jax.Array:
        eff_m = mask & rd_active[:, None]
        z_for_max = jnp.where(eff_m, z, jnp.where(rd_active[:, None], -1.0e30, 0.0))
        m_val = lax.stop_gradient(jnp.max(z_for_max, axis=-1, keepdims=True))
        z_in = jnp.where(eff_m, z - m_val, 0.0)
        exp_sum = jnp.sum(jnp.where(eff_m, jnp.exp(z_in), 0.0), axis=-1)
        safe_sum = jnp.where(rd_active, jnp.maximum(exp_sum, 1.0e-30), 1.0)
        return m_val[:, 0] + jnp.log(safe_sum)

    z_d = _masked_lse(s_d)
    z_r = _masked_lse(s_r)
    z_max = lax.stop_gradient(jnp.maximum(z_d, z_r))
    z_dr = z_max + jnp.log(jnp.exp(z_d - z_max) + jnp.exp(z_r - z_max))
    log_p_d = z_d - z_dr
    log_p_r = z_r - z_dr
    p_t = jnp.float32(min(max(float(p_dama_target), 0.0), 1.0))
    if one_sided:
        loss_b = jax.nn.relu(jnp.log(jnp.maximum(p_t, jnp.float32(1.0e-6))) - log_p_d)
    else:
        loss_b = -(p_t * log_p_d + (jnp.float32(1.0) - p_t) * log_p_r)
    return jnp.where(rd_active, loss_b, jnp.float32(0.0)), rd_active


def _conditional_riichi_dama_fkl_ragged(
    logits: jax.Array,  # [TC] f32
    valid_c: jax.Array,  # [TC] bool
    g: jax.Array,  # [TC] i32
    g_safe: jax.Array,  # [TC] i32
    desc_i8: jax.Array,  # [TC, 16] i8
    has_win: jax.Array,  # [B] bool
    batch_size: int,
    p_dama_target: float,
    *,
    dama_yaku_live_34: jax.Array | None = None,  # [B, 34] f32 from tokens_bf16[:, 0:34, 112]
    one_sided: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Ragged-candidate parity implementation of conditional log-space Tenpai-Dama-vs-Riichi FKL."""
    B = batch_size
    kind_c = desc_i8[:, 1].astype(jnp.int32)
    face_c = desc_i8[:, 3].astype(jnp.int32)
    decl_rii_c = desc_i8[:, 6].astype(jnp.int32)
    s_r = valid_c & ((kind_c == 3) | (decl_rii_c > 0))
    face_clip = jnp.clip(face_c, 0, 33)
    rii_face_oh = jnp.where(
        (s_r & (face_c >= 0))[:, None],
        jax.nn.one_hot(face_clip, 34, dtype=jnp.int32),
        jnp.int32(0),
    )
    rii_face_b = jax.ops.segment_sum(rii_face_oh, g, num_segments=B + 1)[:B]  # [B, 34]
    matches_riichi_face = (face_c >= 0) & (rii_face_b[g_safe, face_clip] > 0)
    s_d = valid_c & ((kind_c == 1) | (kind_c == 2)) & (decl_rii_c == 0) & matches_riichi_face
    if one_sided and (dama_yaku_live_34 is not None):
        has_dama_yaku_c = (face_c >= 0) & (
            dama_yaku_live_34.astype(jnp.float32)[g_safe, face_clip] >= jnp.float32(0.5)
        )
        s_r = s_r & has_dama_yaku_c
        s_d = s_d & has_dama_yaku_c
    has_r = jax.ops.segment_sum(s_r.astype(jnp.int32), g, num_segments=B + 1)[:B] > 0
    has_d = jax.ops.segment_sum(s_d.astype(jnp.int32), g, num_segments=B + 1)[:B] > 0
    rd_active = (~has_win) & has_r & has_d
    z = logits.astype(jnp.float32)

    def _seg_masked_lse(mask_c: jax.Array) -> jax.Array:
        eff_c = mask_c & rd_active[g_safe]
        z_for_max = jnp.where(eff_c, z, -1.0e30)
        m_raw = lax.stop_gradient(jax.ops.segment_max(z_for_max, g, num_segments=B + 1)[:B])
        m_val = jnp.where(rd_active, m_raw, 0.0)
        z_in = jnp.where(eff_c, z - m_val[g_safe], 0.0)
        exp_sum = jax.ops.segment_sum(jnp.where(eff_c, jnp.exp(z_in), 0.0), g, num_segments=B + 1)[
            :B
        ]
        safe_sum = jnp.where(rd_active, jnp.maximum(exp_sum, 1.0e-30), 1.0)
        return m_val + jnp.log(safe_sum)

    z_d = _seg_masked_lse(s_d)
    z_r = _seg_masked_lse(s_r)
    z_max = lax.stop_gradient(jnp.maximum(z_d, z_r))
    z_dr = z_max + jnp.log(jnp.exp(z_d - z_max) + jnp.exp(z_r - z_max))
    log_p_d = z_d - z_dr
    log_p_r = z_r - z_dr
    p_t = jnp.float32(min(max(float(p_dama_target), 0.0), 1.0))
    if one_sided:
        loss_b = jax.nn.relu(jnp.log(jnp.maximum(p_t, jnp.float32(1.0e-6))) - log_p_d)
    else:
        loss_b = -(p_t * log_p_d + (jnp.float32(1.0) - p_t) * log_p_r)
    return jnp.where(rd_active, loss_b, jnp.float32(0.0)), rd_active


def kl_cov_selection_weights(
    old_logp: jax.Array,
    adv: jax.Array,
    valid_mask: jax.Array,
    *,
    kl_cov_frac: float,
) -> tuple[jax.Array, jax.Array]:
    """Compute continuous top-``kl_cov_frac`` positive-covariance selection weights (static XLA).

    Implements the empirical covariance signal from KL-Cov / Clip-Cov (Cui et al., May 2025,
    arXiv:2505.22617):
    ``Cov_i = (old_logp_i - mean_valid(old_logp)) * (adv_i - mean_valid(adv))``, strictly masked
    over ``valid_mask`` so padded/invalid entries never leak into batch means or selection.

    Only tokens with strictly positive covariance (``Cov_i > 0``) receive non-zero weight,
    because negative covariance increases policy entropy. Uses static-shape ``lax.top_k`` bounded
    by ``ceil(kl_cov_frac * N)`` plus a scalar threshold gather ``top_vals[k_valid - 1]`` so
    XLA/TPU shapes remain strictly static regardless of dynamic ``sum(valid_mask)``.

    When ``kl_cov_frac * n_valid < 1.0`` (e.g. small microbatches or 1v3 league batches), the
    selected top-1 positive-covariance token receives fractional weight ``kl_cov_frac * n_valid``
    in ``(0.0, 1.0)`` so ``sum(top_weight) / n_valid == kl_cov_frac`` without small-batch overshoot.
    Ties at the threshold are weighted symmetrically so selection stays permutation-invariant.

    Returns detached ``(top_weight, cov_raw)`` (both float32 matching ``old_logp.shape``).
    """
    frac = float(kl_cov_frac)
    if (not math.isfinite(frac)) or frac < 0.0 or frac > 1.0:
        raise ValueError(f"kl_cov_frac must be finite and in [0.0, 1.0], got {kl_cov_frac!r}")
    if old_logp.shape != adv.shape or old_logp.shape != valid_mask.shape:
        raise ValueError(
            "kl_cov_selection_weights requires matching shapes for old_logp, adv, and valid_mask; "
            f"got old_logp={old_logp.shape}, adv={adv.shape}, valid_mask={valid_mask.shape}"
        )
    orig_shape = old_logp.shape
    flat_size = int(old_logp.size)
    if frac <= 0.0 or flat_size == 0:
        return (
            jnp.zeros(orig_shape, dtype=jnp.float32),
            jnp.zeros(orig_shape, dtype=jnp.float32),
        )

    valid_b = lax.stop_gradient(valid_mask.astype(jnp.bool_).reshape(-1))
    old_lp_f = lax.stop_gradient(old_logp.astype(jnp.float32).reshape(-1))
    adv_f = lax.stop_gradient(adv.astype(jnp.float32).reshape(-1))

    # Sanitize invalid slots before reduction so NaN/Inf/-1e30 padding never leaks.
    old_lp_safe = jnp.where(valid_b, old_lp_f, jnp.float32(0.0))
    adv_safe = jnp.where(valid_b, adv_f, jnp.float32(0.0))
    n_valid_i = jnp.sum(valid_b.astype(jnp.int32))
    n_valid_f = n_valid_i.astype(jnp.float32)
    inv_n_valid = jnp.where(
        n_valid_i > jnp.int32(0),
        jnp.float32(1.0) / jnp.maximum(n_valid_f, jnp.float32(1.0)),
        jnp.float32(0.0),
    )

    mean_old_lp = jnp.sum(old_lp_safe) * inv_n_valid
    mean_adv = jnp.sum(adv_safe) * inv_n_valid
    cov_raw = jnp.where(
        valid_b,
        (old_lp_safe - mean_old_lp) * (adv_safe - mean_adv),
        jnp.float32(0.0),
    )
    cov_masked = jnp.where(valid_b, cov_raw, jnp.float32(-jnp.inf))

    k_cap = min(flat_size, max(1, math.ceil(frac * flat_size)))
    top_vals, _ = lax.top_k(cov_masked, k_cap)
    target_mass = jnp.float32(frac) * n_valid_f
    k_raw = jnp.rint(target_mass).astype(jnp.int32)
    k_max = jnp.minimum(jnp.maximum(n_valid_i, jnp.int32(1)), jnp.int32(k_cap))
    k_valid = jnp.clip(k_raw, jnp.int32(1), k_max)
    thresh = top_vals[k_valid - jnp.int32(1)]

    top_mask = valid_b & (cov_raw >= thresh) & (cov_raw > jnp.float32(0.0))
    elem_weight = jnp.minimum(jnp.float32(1.0), target_mass)
    top_weight = jnp.where(top_mask, elem_weight, jnp.float32(0.0))
    return (
        lax.stop_gradient(top_weight.reshape(orig_shape)),
        lax.stop_gradient(cov_raw.reshape(orig_shape)),
    )
