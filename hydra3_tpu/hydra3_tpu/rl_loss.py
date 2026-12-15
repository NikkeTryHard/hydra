"""Bit-exact Hydra3 v7.2 RL losses, Semi-MDP GAE/Q-Boosting, and static-shape segment ops.

Matches all_actions_qpriv.cu, v72_rl_ops.cu, v72_model_bwd.cu, v72_heads.cu,
and v8_simbav2_hlgauss.cu.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.lax as lax
import jax.numpy as jnp
from jax.scipy.special import erf

from .config import (
    HL_GAUSS_BINS,
    HL_GAUSS_MAX,
    HL_GAUSS_MIN,
    HL_GAUSS_SIGMA,
    V72ModelConfig,
    V72RlConfig,
    hlgauss_bin_edges,
)
from .model import ParamsDict, b1_cd1_fused_kl_loss, forward_model


# ---------------------------------------------------------------------------
# Static-shape ragged segment primitives (cand_game_id == B is padding bucket)
# ---------------------------------------------------------------------------

def segment_log_softmax(logits: jax.Array, cand_game_id: jax.Array, batch_size: int) -> tuple[jax.Array, jax.Array]:
    """Static-shape segment log-softmax & probs over [max_TC] candidates."""
    B = batch_size
    g = cand_game_id.astype(jnp.int32)
    valid = g < B
    logits_f = logits.astype(jnp.float32)
    masked = jnp.where(valid, logits_f, -1.0e30)
    m = jax.ops.segment_max(masked, g, num_segments=B + 1)
    shifted = jnp.where(valid, logits_f - m[g], -1.0e30)
    e = jnp.where(valid, jnp.exp(shifted), 0.0)
    s = jax.ops.segment_sum(e, g, num_segments=B + 1)
    log_z = m + jnp.log(jnp.maximum(s, 1.0e-30))
    logp = jnp.where(valid, logits_f - log_z[g], -1.0e30)
    p = jnp.where(valid, e / jnp.maximum(s[g], 1.0e-30), 0.0)
    return logp, p


def sample_gumbel_actions(
    rng_key: jax.Array,
    logits: jax.Array,
    cand_game_id: jax.Array,
    cand_offsets: jax.Array,
    legal_counts: jax.Array,
    batch_size: int,
    *,
    temperature: float = 1.0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Independent Threefry Gumbel-Max sampling (zero XOR reuse, open (0, 1) uniform).

    Returns:
      chosen_local: [B] int32 (0..lc_b - 1)
      chosen_flat:  [B] int32 (cand_offsets[b] + chosen_local[b])
      logp_all:     [max_TC] f32 (exact behavior log-probs at sampling temperature)
      chosen_logp:  [B] f32
    """
    B = batch_size
    M = logits.shape[0]
    g = cand_game_id.astype(jnp.int32)
    valid = g < B
    scaled = logits.astype(jnp.float32) / float(temperature) if temperature != 1.0 else logits.astype(jnp.float32)
    logp, _ = segment_log_softmax(scaled, g, B)

    # Strictly open (0, 1) uniform to avoid log(0) / infinite Gumbel
    u = jax.random.uniform(rng_key, shape=(M,), dtype=jnp.float32, minval=1.0e-7, maxval=1.0 - 1.0e-7)
    gumbel = -jnp.log(-jnp.log(u))
    noisy = jnp.where(valid, logp + gumbel, -1.0e30)

    # Segment argmax via max + tie-broken index recovery
    best_val = jax.ops.segment_max(noisy, g, num_segments=B + 1)
    is_best = valid & (noisy >= best_val[g] - 1.0e-7)
    idx_ar = jnp.arange(M, dtype=jnp.int32)
    # Pick minimum index achieving max (deterministic tie-break)
    cand_idx = jnp.where(is_best, idx_ar, M)
    chosen_flat = jax.ops.segment_min(cand_idx, g, num_segments=B + 1)[:B]
    chosen_flat = jnp.where(chosen_flat >= M, cand_offsets.astype(jnp.int32), chosen_flat)
    chosen_local = jnp.clip(chosen_flat - cand_offsets.astype(jnp.int32), 0, jnp.maximum(legal_counts.astype(jnp.int32) - 1, 0))
    chosen_flat = cand_offsets.astype(jnp.int32) + chosen_local
    chosen_logp = logp[chosen_flat]
    return chosen_local, chosen_flat, logp, chosen_logp


def sample_gumbel_actions_dense_bk(
    rng_key: jax.Array,
    logits_bk: jax.Array,
    cand_offsets: jax.Array | None,
    legal_counts: jax.Array,
    *,
    temperature: float = 1.0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Zero-SparseCore dense [B, 32] Gumbel-Max sampling (NO segment_max/sum/min!).

    Returns:
      chosen_local: [B] int32 (0..lc_b - 1)
      chosen_flat:  [B] int32 (cand_offsets[b] + chosen_local[b], or chosen_local if cand_offsets is None)
      logp_bk:      [B, 32] f32 (exact behavior log-probs at sampling temperature)
      chosen_logp:  [B] f32
    """
    B, K_MAX = logits_bk.shape
    slot_k = jnp.arange(K_MAX, dtype=jnp.int32)[None, :]
    lc_i32 = legal_counts.astype(jnp.int32)
    valid_bk = slot_k < lc_i32[:, None]

    scaled = (
        logits_bk.astype(jnp.float32) / float(temperature)
        if temperature != 1.0
        else logits_bk.astype(jnp.float32)
    )
    masked = jnp.where(valid_bk, scaled, -1.0e30)
    logp_bk = jnp.where(valid_bk, jax.nn.log_softmax(masked, axis=-1), -1.0e30)

    u = jax.random.uniform(rng_key, shape=(B, K_MAX), dtype=jnp.float32, minval=1.0e-7, maxval=1.0 - 1.0e-7)
    gumbel = -jnp.log(-jnp.log(u))
    noisy = jnp.where(valid_bk, logp_bk + gumbel, -1.0e30)
    chosen_local = jnp.argmax(noisy, axis=-1).astype(jnp.int32)
    chosen_local = jnp.clip(chosen_local, 0, jnp.maximum(lc_i32 - 1, 0))
    chosen_flat = (
        cand_offsets.astype(jnp.int32) + chosen_local if cand_offsets is not None else chosen_local
    )
    chosen_logp = logp_bk[jnp.arange(B, dtype=jnp.int32), chosen_local]
    return chosen_local, chosen_flat, logp_bk, chosen_logp


# ---------------------------------------------------------------------------
# 21-bin HL-Gauss & ValueHead / BeliefHead losses
# ---------------------------------------------------------------------------

def hlgauss_target_probs(targets: jax.Array) -> jax.Array:
    """Exact truncated-Gaussian CDF targets on [-24000, +24000], sigma=1800, 21 bins."""
    edges = hlgauss_bin_edges()  # [22]
    y = jnp.clip(targets.astype(jnp.float32), HL_GAUSS_MIN, HL_GAUSS_MAX)[:, None]  # [B, 1]
    inv_s = (1.0 / math.sqrt(2.0)) / max(HL_GAUSS_SIGMA, 1.0e-6)
    phi = 0.5 * (1.0 + erf((edges[None, :] - y) * inv_s))  # [B, 22]
    denom = jnp.maximum(phi[:, -1:] - phi[:, :1], 1.0e-7)
    probs = jnp.maximum(phi[:, 1:] - phi[:, :-1], 0.0) / denom
    return probs  # [B, 21]


def hlgauss_ce_loss(logits: jax.Array, targets: jax.Array, mask: jax.Array | None = None) -> jax.Array:
    """Exact masked HL-Gauss CE (v8_simbav2_hlgauss.cu:264-316)."""
    p_tgt = hlgauss_target_probs(targets)
    log_p = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
    per_row = -jnp.sum(p_tgt * log_p, axis=-1)  # [B]
    if mask is None:
        return jnp.mean(per_row)
    w = jnp.maximum(mask.astype(jnp.float32), 0.0)
    w_tot = jnp.sum(w)
    inv_denom = jnp.where(w_tot > 0.0, 1.0 / jnp.maximum(w_tot, 1.0e-30), 0.0)
    return jnp.sum(w * per_row) * inv_denom


def rank4_soft_ce_loss(logits: jax.Array, soft_targets: jax.Array) -> jax.Array:
    """Exact 4-seat simultaneous rank4 soft-CE (ALWAYS divided by 4*B; v72_heads.cu:734-802)."""
    # logits: [B, 4, 4], soft_targets: [B, 4, 4]
    qsum = jnp.sum(soft_targets.astype(jnp.float32), axis=-1, keepdims=True)
    active = qsum > 0.5
    q = jnp.where(active, soft_targets.astype(jnp.float32) / jnp.maximum(qsum, 1.0e-30), 0.0)
    log_p = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
    per_seat = -jnp.sum(q * log_p, axis=-1)
    return jnp.sum(jnp.where(active[..., 0], per_seat, 0.0)) / float(logits.shape[0] * 4)


def unpack_b2_bits(mask_u32_pair: jax.Array) -> jax.Array:
    """Unpack little-endian uint32 [B, 3, 2] (lo=bits 0..31, hi=bits 32..33) into [B, 3, 34] f32.

    Avoids JAX's default uint64 -> uint32 truncation (which would otherwise drop bits 32-33!).
    """
    if mask_u32_pair.ndim == 2:
        # Backward compatibility if uint64 [B, 3] is passed with x64 enabled
        bits = jnp.arange(34, dtype=mask_u32_pair.dtype)[None, None, :]
        return (((mask_u32_pair[..., None] >> bits) & 1) != 0).astype(jnp.float32)
    lo = mask_u32_pair[..., 0].astype(jnp.uint32)
    hi = mask_u32_pair[..., 1].astype(jnp.uint32)
    bits32 = jnp.arange(32, dtype=jnp.uint32)[None, None, :]
    bits2 = jnp.arange(2, dtype=jnp.uint32)[None, None, :]
    b_lo = (((lo[..., None] >> bits32) & jnp.uint32(1)) != 0).astype(jnp.float32)
    b_hi = (((hi[..., None] >> bits2) & jnp.uint32(1)) != 0).astype(jnp.float32)
    return jnp.concatenate([b_lo, b_hi], axis=-1)


def bce_with_logits_mean(logits: jax.Array, targets: jax.Array) -> jax.Array:
    """Exact elementwise BCE-with-logits mean over [B, 3, 34] (102*B denominator)."""
    x = logits.astype(jnp.float32)
    y = targets.astype(jnp.float32)
    loss = jnp.maximum(x, 0.0) - x * y + jnp.log1p(jnp.exp(-jnp.abs(x)))
    return jnp.mean(loss)


# ---------------------------------------------------------------------------
# Exact 4-seat Semi-MDP GAE & Fan-Farina Q-Boosting (v72_rl_ops.cu:540-762)
# ---------------------------------------------------------------------------

class GaeOutputs(NamedTuple):
    adv_td: jax.Array          # [T, B] f32
    returns: jax.Array         # [T, B] f32
    rank4_soft_tgt: jax.Array  # [T, B, 4, 4] f32 (actor-relative)
    hlgauss_tgt: jax.Array     # [T, B] f32
    hlgauss_mask: jax.Array    # [T, B] f32


def compute_semimdp_gae(
    *,
    actor_seat: jax.Array,      # [T, B] int32 (0..3)
    rewards4: jax.Array,        # [T, B, 4] f32 (absolute seat rewards)
    ds4_pts: jax.Array,         # [T, B, 4] f32 (absolute seat score delta in points)
    term_done: jax.Array,       # [T, B] bool
    kyoku_done: jax.Array,      # [T, B] bool
    term_rank4_abs: jax.Array,  # [T, B, 4] int32 (final rank 0..3 per absolute seat)
    v_exp: jax.Array,           # [T, B] f32 (E_{beh}[Q_priv])
    q_chosen: jax.Array,        # [T, B] f32 (Q_priv(a_ch))
    boot_rp_abs: jax.Array,     # [B, 4, 4] f32 (post-horizon privq_ema rank probs, absolute seats)
    u4: jax.Array,              # [4] f32
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    use_q_boost: bool = True,
) -> GaeOutputs:
    """Exact reverse-time 4-seat Semi-MDP GAE & Q-Boosting matching v72_rl_ops.cu:540-762."""
    B = actor_seat.shape[1]
    u4_f = u4.astype(jnp.float32)
    init_nv = jnp.sum(boot_rp_abs * u4_f[None, None, :], axis=-1)  # [B, 4]
    init_carry = (
        jnp.zeros((B, 4), dtype=jnp.float32),  # gae[B, 4]
        init_nv,                               # nv[B, 4]
        jnp.zeros((B, 4), dtype=jnp.float32),  # ar[B, 4]
        boot_rp_abs.astype(jnp.float32),       # rp[B, 4, 4]
        jnp.zeros((B, 4), dtype=jnp.float32),  # kp[B, 4]
        jnp.zeros((B, 4), dtype=jnp.bool_),    # kres_mask[B, 4]
    )

    b_idx = jnp.arange(B, dtype=jnp.int32)
    rel_offs = jnp.arange(4, dtype=jnp.int32)[None, :]  # [1, 4]

    def _rev_step(carry, xs):
        gae, nv, ar, rp, kp, kres = carry
        s_t, rew_t, ds_t, tdone_t, kdone_t, trk_t, v_t, q_t = xs

        # 1. Terminal hanchan reset
        td_b = tdone_t[:, None]  # [B, 1]
        gae = jnp.where(td_b, 0.0, gae)
        nv = jnp.where(td_b, 0.0, nv)
        ar = jnp.where(td_b, 0.0, ar)
        term_oh = jax.nn.one_hot(jnp.clip(trk_t, 0, 3), 4, dtype=jnp.float32)  # [B, 4, 4]
        rp = jnp.where(td_b[:, :, None], term_oh, rp)

        # 2. Kyoku boundary reset
        is_kyoku = (tdone_t | kdone_t)[:, None]  # [B, 1]
        kp = jnp.where(is_kyoku, 0.0, kp)
        kres = jnp.where(is_kyoku, True, kres)

        # 3. Accumulate all 4 seats' rewards & kyoku score deltas
        ar = ar + rew_t
        kp = kp + ds_t

        # 4. Acting seat s_t GAE / Q-Boosting update
        ar_s = ar[b_idx, s_t]
        nv_s = nv[b_idx, s_t]
        gae_s = gae[b_idx, s_t]

        if use_q_boost:
            delta_plus = ar_s + gamma * nv_s - q_t
            trace = delta_plus + (gamma * gae_lambda) * gae_s
            adv_t = (q_t - v_t) + trace
            ret_t = q_t + trace
        else:
            delta = ar_s + gamma * nv_s - v_t
            trace = delta + (gamma * gae_lambda) * gae_s
            adv_t = trace
            ret_t = trace + v_t

        # 5. Update ONLY acting seat s_t
        seat_mask = jax.nn.one_hot(s_t, 4, dtype=jnp.bool_)  # [B, 4]
        gae = jnp.where(seat_mask, trace[:, None], gae)
        ar = jnp.where(seat_mask, 0.0, ar)
        nv = jnp.where(seat_mask, v_t[:, None], nv)

        # 6. Rotate rp from absolute seats to actor-relative seats [B, 4, 4]
        abs_for_rel = (s_t[:, None] + rel_offs) & 3  # [B, 4]
        rk4_rel = rp[b_idx[:, None], abs_for_rel]    # [B, 4, 4]
        hlg_tgt = kp[b_idx, s_t]
        hlg_mask = kres[b_idx, s_t].astype(jnp.float32)

        return (gae, nv, ar, rp, kp, kres), (adv_t, ret_t, rk4_rel, hlg_tgt, hlg_mask)

    _, (adv_td, returns, rank4_soft_tgt, hlgauss_tgt, hlgauss_mask) = lax.scan(
        _rev_step,
        init_carry,
        (actor_seat, rewards4, ds4_pts, term_done, kyoku_done, term_rank4_abs, v_exp, q_chosen),
        reverse=True,
    )
    return GaeOutputs(
        adv_td=adv_td,
        returns=returns,
        rank4_soft_tgt=rank4_soft_tgt,
        hlgauss_tgt=hlgauss_tgt,
        hlgauss_mask=hlgauss_mask,
    )


# ---------------------------------------------------------------------------
# Coupled-Clipping DR/VRPO + DAPO Dual-Clip + Win-Masked Entropy/KL Actor Loss
# ---------------------------------------------------------------------------

def _classify_decisions(desc_i8: jax.Array, cand_game_id: jax.Array, batch_size: int) -> tuple[jax.Array, jax.Array]:
    """Classify per-state win_legal & 4-cat action type (v72_rl_ops.cu:116-135, 179-192)."""
    B = batch_size
    g = cand_game_id.astype(jnp.int32)
    valid = g < B
    kind = desc_i8[:, 1].astype(jnp.int32)

    is_win = (valid & ((kind == 9) | (kind == 10))).astype(jnp.int32)  # Ron=9, Tsumo=10
    is_riichi = (valid & (kind == 3)).astype(jnp.int32)                # RiichiDiscard=3
    is_meld = (valid & (kind >= 4) & (kind <= 8)).astype(jnp.int32)    # Chi..Kakan=4..8
    is_disc = (valid & ((kind == 1) | (kind == 2))).astype(jnp.int32)  # Discard=1, Tsumogiri=2

    has_win = jax.ops.segment_sum(is_win, g, num_segments=B + 1)[:B] > 0
    has_riichi = jax.ops.segment_sum(is_riichi, g, num_segments=B + 1)[:B] > 0
    has_meld = jax.ops.segment_sum(is_meld, g, num_segments=B + 1)[:B] > 0
    has_disc = jax.ops.segment_sum(is_disc, g, num_segments=B + 1)[:B] > 0

    cat = jnp.where(has_riichi, 1, jnp.where(has_meld, 2, jnp.where(has_disc, 0, 3)))
    return has_win, cat


def actor_minibatch_loss(
    actor_params: ParamsDict,
    cfg: V72ModelConfig,
    rl_cfg: V72RlConfig,
    *,
    tokens_bf16: jax.Array,        # [B, 39, 96] or [B, 39, 128] bf16/u16
    events_u32: jax.Array,         # [B, 72] u32
    event_lens: jax.Array,         # [B] i32
    desc_i8: jax.Array | None = None,      # [max_TC, 16] i8 (legacy compact path)
    cand_game_id: jax.Array | None = None, # [max_TC] i32 (legacy compact path)
    desc_bk: jax.Array | None = None,      # [B, 32, 16] i8 (Wave-8 host-preformatted fast path!)
    legal_counts: jax.Array,       # [B] u8/i32
    chosen_flat: jax.Array | None = None,  # [B] i32 (legacy)
    chosen_local: jax.Array | None = None, # [B] i32 in 0..31 (Wave-8 dense path)
    old_logp: jax.Array,           # [B, 32] or [max_TC] f32
    ema_logp: jax.Array,           # [B, 32] or [max_TC] f32
    q_priv: jax.Array,             # [B, 32] or [max_TC] f32 (stop_grad)
    adv_td: jax.Array,             # [B] f32
    hero_mask: jax.Array,          # [B] bool
    rank4_soft_tgt: jax.Array,     # [B, 4, 4] f32
    hlgauss_tgt: jax.Array,        # [B] f32
    hlgauss_mask: jax.Array,       # [B] f32
    b1_target_u8: jax.Array,       # [B, 4, 37] u8
    b2_wait_u64: jax.Array,        # [B, 3] u64 or [B, 3, 2] u32
    b2_danger_u64: jax.Array,      # [B, 3] u64 or [B, 3, 2] u32
    alpha_q: jax.Array,            # scalar f32
    ent_scale: jax.Array,          # scalar f32
    kl_unif_beta: jax.Array | None = None,  # optional scheduled scalar f32
    cand_offsets: jax.Array | None = None,  # [B] i32 (enables zero-scatter dense MXU EditScorer)
    kernel_ops: dict | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Exact single-tick Actor Coupled-Clipping DR/VRPO + Reg + Aux loss."""
    B = tokens_bf16.shape[0]
    b1_tgt = b1_target_u8.astype(jnp.float32)
    b1_row = jnp.sum(b1_tgt, axis=-1)  # [B, 4]
    b1_col = jnp.sum(b1_tgt, axis=-2)  # [B, 37]

    use_dense_bk = (desc_bk is not None) or (cand_offsets is not None)
    out = forward_model(
        actor_params,
        cfg,
        tokens_bf16,
        events_u32=events_u32,
        event_lens=event_lens,
        desc_i8=desc_i8,
        cand_game_id=cand_game_id,
        desc_bk=desc_bk,
        cand_offsets=cand_offsets,
        legal_counts=legal_counts,
        return_dense_bk=use_dense_bk,
        cd1_row_sums=None,
        cd1_col_sums=None,
        kernel_ops=kernel_ops,
    )
    assert out.action_logits is not None

    active_b = (legal_counts.astype(jnp.int32) >= 2) & hero_mask.astype(jnp.bool_)
    r_lo = 1.0 - rl_cfg.clip_lo
    r_hi = 1.0 + rl_cfg.clip_hi
    a_td = lax.stop_gradient(adv_td.astype(jnp.float32))
    cat_w_lut = jnp.asarray(rl_cfg.ent_cat_weights, dtype=jnp.float32)

    if use_dense_bk:
        # Zero-segment_sum dense [B, 32] actor loss (eliminates 11 VPU scatter reductions!)
        K_MAX = 32
        slot_k = jnp.arange(K_MAX, dtype=jnp.int32)[None, :]
        lc_i32 = legal_counts.astype(jnp.int32)[:, None]
        valid_bk = slot_k < lc_i32
        flat_src = None
        if desc_bk is None or old_logp.ndim != 2 or ema_logp.ndim != 2 or q_priv.ndim != 2:
            assert desc_i8 is not None and cand_offsets is not None
            TC = desc_i8.shape[0]
            offs_i32 = cand_offsets.astype(jnp.int32)[:, None]
            flat_src = jnp.where(valid_bk, jnp.minimum(offs_i32 + slot_k, TC - 1), 0)

        logits_bk = out.action_logits  # [B, 32] f32 directly (no [B,32]->[TC] scatter!)
        masked_logits = jnp.where(valid_bk, logits_bk, -1.0e30)
        logp_bk = jnp.where(valid_bk, jax.nn.log_softmax(masked_logits, axis=-1), -1.0e30)
        pi_bk = jnp.where(valid_bk, jnp.exp(logp_bk), 0.0)

        old_lp_bk = (
            lax.stop_gradient(old_logp.astype(jnp.float32))
            if old_logp.ndim == 2
            else lax.stop_gradient(old_logp.astype(jnp.float32))[flat_src]
        )
        ema_lp_bk = (
            lax.stop_gradient(ema_logp.astype(jnp.float32))
            if ema_logp.ndim == 2
            else lax.stop_gradient(ema_logp.astype(jnp.float32))[flat_src]
        )
        q_sg_bk = (
            lax.stop_gradient(q_priv.astype(jnp.float32))
            if q_priv.ndim == 2
            else lax.stop_gradient(q_priv.astype(jnp.float32))[flat_src]
        )

        p_old_bk = jnp.where(valid_bk, jnp.exp(old_lp_bk), 0.0)
        z_old = jnp.sum(p_old_bk, axis=-1)
        v_exp_num = jnp.sum(p_old_bk * q_sg_bk, axis=-1)
        v_exp = jnp.where(z_old > 1.0e-7, v_exp_num / jnp.maximum(z_old, 1.0e-30), v_exp_num)

        ratio_bk = jnp.exp(jnp.clip(logp_bk - old_lp_bk, -20.0, 20.0))
        ratio_clip_bk = jnp.clip(ratio_bk, r_lo, r_hi)
        a_q_bk = jnp.where(
            alpha_q > 0.0,
            jnp.clip(q_sg_bk - v_exp[:, None], -rl_cfg.adv_clip, rl_cfg.adv_clip),
            0.0,
        )
        h_q_bk = jnp.minimum(ratio_bk * a_q_bk, ratio_clip_bk * a_q_bk)
        sum_pold_hq = jnp.sum(jnp.where(valid_bk, p_old_bk * h_q_bk, 0.0), axis=-1)

        if chosen_local is not None:
            ch_local = jnp.clip(chosen_local.astype(jnp.int32), 0, K_MAX - 1)
        else:
            assert chosen_flat is not None and cand_offsets is not None
            ch_local = jnp.clip(chosen_flat.astype(jnp.int32) - cand_offsets.astype(jnp.int32), 0, K_MAX - 1)
        # Vectorized masked-select reduction instead of `arr[b_ar, ch_local]`:
        # 100% NaN-safe on padded invalid slots and eliminates 3 `stablehlo.scatter`
        # VJP ops in `actor_mb_step_fn` (pure VPU `select` in backward).
        ch_mask = jnp.arange(K_MAX, dtype=jnp.int32)[None, :] == ch_local[:, None]
        ch_ratio = jnp.sum(jnp.where(ch_mask, ratio_bk, 0.0), axis=-1)
        ch_ratio_clip = jnp.sum(jnp.where(ch_mask, ratio_clip_bk, 0.0), axis=-1)
        ch_hq = jnp.sum(jnp.where(ch_mask, h_q_bk, 0.0), axis=-1)

        if desc_bk is not None:
            kind_bk = desc_bk[:, :, 1].astype(jnp.int32)
        else:
            assert desc_i8 is not None and flat_src is not None
            kind_bk = desc_i8[flat_src, 1].astype(jnp.int32)
        has_win = jnp.any(valid_bk & ((kind_bk == 9) | (kind_bk == 10)), axis=-1)
        has_riichi = jnp.any(valid_bk & (kind_bk == 3), axis=-1)
        has_meld = jnp.any(valid_bk & (kind_bk >= 4) & (kind_bk <= 8), axis=-1)
        has_disc = jnp.any(valid_bk & ((kind_bk == 1) | (kind_bk == 2)), axis=-1)
        cat = jnp.where(has_riichi, 1, jnp.where(has_meld, 2, jnp.where(has_disc, 0, 3)))

        neg_ent_b = jnp.sum(jnp.where(valid_bk, pi_bk * logp_bk, 0.0), axis=-1)
        kl_ema_b = jnp.sum(jnp.where(valid_bk, pi_bk * (logp_bk - ema_lp_bk), 0.0), axis=-1)
        kl_old_b = jnp.sum(jnp.where(valid_bk, pi_bk * (logp_bk - old_lp_bk), 0.0), axis=-1)
    else:
        assert desc_i8 is not None and cand_game_id is not None and chosen_flat is not None
        g = cand_game_id.astype(jnp.int32)
        valid_c = g < B
        active_c = valid_c & active_b[jnp.minimum(g, B - 1)]

        logp, pi = segment_log_softmax(out.action_logits, g, B)
        old_lp = lax.stop_gradient(old_logp.astype(jnp.float32))
        p_old = jnp.where(valid_c, jnp.exp(old_lp), 0.0)
        z_old = jax.ops.segment_sum(p_old, g, num_segments=B + 1)[:B]
        q_sg = lax.stop_gradient(q_priv.astype(jnp.float32))
        v_exp_num = jax.ops.segment_sum(p_old * q_sg, g, num_segments=B + 1)[:B]
        v_exp = jnp.where(z_old > 1.0e-7, v_exp_num / jnp.maximum(z_old, 1.0e-30), v_exp_num)

        ratio = jnp.exp(jnp.clip(logp - old_lp, -20.0, 20.0))
        ratio_clip = jnp.clip(ratio, r_lo, r_hi)

        a_q = jnp.where(
            alpha_q > 0.0,
            jnp.clip(q_sg - v_exp[jnp.minimum(g, B - 1)], -rl_cfg.adv_clip, rl_cfg.adv_clip),
            0.0,
        )
        h_q = jnp.minimum(ratio * a_q, ratio_clip * a_q)
        sum_pold_hq = jax.ops.segment_sum(jnp.where(active_c, p_old * h_q, 0.0), g, num_segments=B + 1)[:B]

        ch_ratio = ratio[chosen_flat]
        ch_ratio_clip = ratio_clip[chosen_flat]
        ch_hq = h_q[chosen_flat]

        has_win, cat = _classify_decisions(desc_i8, g, B)
        neg_ent_b = jax.ops.segment_sum(jnp.where(active_c, pi * logp, 0.0), g, num_segments=B + 1)[:B]
        kl_ema_b = jax.ops.segment_sum(
            jnp.where(active_c, pi * (logp - lax.stop_gradient(ema_logp.astype(jnp.float32))), 0.0),
            g,
            num_segments=B + 1,
        )[:B]
        kl_old_b = jax.ops.segment_sum(
            jnp.where(active_c, pi * (logp - old_lp), 0.0), g, num_segments=B + 1
        )[:B]

    m_uc = jnp.minimum(ch_ratio * a_td, ch_ratio_clip * a_td)
    if rl_cfg.dual_clip > 1.0:
        dual_clipped = (a_td < 0.0) & (m_uc < rl_cfg.dual_clip * a_td)
        h_dapo = jnp.where(a_td < 0.0, jnp.maximum(m_uc, rl_cfg.dual_clip * a_td), m_uc)
    else:
        dual_clipped = jnp.zeros_like(active_b)
        h_dapo = m_uc

    if rl_cfg.dr_control_variate:
        pg_per_b = -h_dapo + alpha_q * (ch_hq - sum_pold_hq)
    else:
        pg_per_b = -(1.0 - alpha_q) * h_dapo - alpha_q * sum_pold_hq

    l_pg = jnp.sum(jnp.where(active_b, pg_per_b, 0.0)) / float(B)
    ku_b = rl_cfg.kl_unif_beta if kl_unif_beta is None else kl_unif_beta
    ent_w = jnp.where(has_win, 0.0, cat_w_lut[cat] * ent_scale + ku_b)
    reg_per_b = ent_w * neg_ent_b + rl_cfg.kl_ema_beta * kl_ema_b + rl_cfg.kl_old_beta * kl_old_b
    l_reg = jnp.sum(jnp.where(active_b, reg_per_b, 0.0)) / float(B)

    # Auxiliary losses (ValueHead + B1_CD1 + B2a/b)
    l_rk4 = rank4_soft_ce_loss(out.rank4_logits, rank4_soft_tgt)
    l_hlg = hlgauss_ce_loss(out.hlgauss_logits, hlgauss_tgt, hlgauss_mask)
    l_b1 = b1_cd1_fused_kl_loss(out.b1_logits, b1_tgt, b1_row, b1_col)
    l_b2a = bce_with_logits_mean(out.b2_wait_logits, unpack_b2_bits(b2_wait_u64))
    l_b2b = bce_with_logits_mean(out.b2_danger_logits, unpack_b2_bits(b2_danger_u64))

    total_loss = (
        l_pg
        + l_reg
        + rl_cfg.rank4_weight * l_rk4
        + rl_cfg.hlgauss_weight * l_hlg
        + rl_cfg.b1_weight * l_b1
        + rl_cfg.b2_weight * l_b2a
        + rl_cfg.b2_weight * l_b2b
    )

    n_act = jnp.maximum(jnp.sum(active_b.astype(jnp.float32)), 1.0)
    approx_kl = jnp.sum(jnp.where(active_b, kl_old_b, 0.0)) / n_act
    mean_ent = jnp.sum(jnp.where(active_b, -neg_ent_b, 0.0)) / n_act
    mean_kl_ema = jnp.sum(jnp.where(active_b, kl_ema_b, 0.0)) / n_act
    clip_frac = jnp.sum(
        jnp.where(active_b, ((ch_ratio < r_lo) | (ch_ratio > r_hi)).astype(jnp.float32), 0.0)
    ) / n_act
    dual_clip_frac = jnp.sum(jnp.where(active_b, dual_clipped.astype(jnp.float32), 0.0)) / n_act
    ratio_dev_mean = jnp.sum(jnp.where(active_b, jnp.abs(ch_ratio - 1.0), 0.0)) / n_act

    aux = {
        "loss_total": total_loss,
        "loss_pg": l_pg,
        "loss_rk4": l_rk4,
        "loss_hlg": l_hlg,
        "loss_b1": l_b1,
        "loss_b2a": l_b2a,
        "loss_b2b": l_b2b,
        "entropy": mean_ent,
        "kl_ema": mean_kl_ema,
        "approx_kl": approx_kl,
        "clip_frac": clip_frac,
        "dual_clip_frac": dual_clip_frac,
        "ratio_dev_mean": ratio_dev_mean,
    }
    return total_loss, aux


def privq_minibatch_loss(
    privq_params: ParamsDict,
    cfg: V72ModelConfig,
    rl_cfg: V72RlConfig,
    *,
    tokens_priv_bf16: jax.Array,   # [B, 39, 104] bf16 OR [B, 39, 96] when tokens_priv_extra_bf16 is given
    tokens_priv_extra_bf16: jax.Array | None = None,  # optional [B, 39, 8] bf16 split-stem fast path
    events_u32: jax.Array,         # [B, 72] u32
    event_lens: jax.Array,         # [B] i32
    desc_i8: jax.Array | None = None,      # [max_TC, 16] i8
    cand_game_id: jax.Array | None = None, # [max_TC] i32
    chosen_flat: jax.Array | None = None,  # [B] i32
    chosen_desc_i8: jax.Array | None = None,  # [B, 16] i8 (direct compact replay input!)
    returns: jax.Array,            # [B] f32
    rank4_soft_tgt: jax.Array,     # [B, 4, 4] f32
    hlgauss_tgt: jax.Array,        # [B] f32
    hlgauss_mask: jax.Array,       # [B] f32
    u4: jax.Array,                 # [4] f32
    kernel_ops: dict | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Exact single-tick PrivQCritic DistQ-Rank4 + MSE + ValueHead loss (v72_rl_trainer.cu:3279-3392)."""
    B = tokens_priv_bf16.shape[0]
    # Score ONLY the chosen action per game via zero-scatter edit_scorer_chosen_forward (~25x faster!)
    if chosen_desc_i8 is not None:
        chosen_desc = chosen_desc_i8
    else:
        assert desc_i8 is not None and chosen_flat is not None
        chosen_desc = desc_i8[chosen_flat]  # [B, 16] i8
    out = forward_model(
        privq_params,
        cfg,
        tokens_priv_bf16,
        tokens_priv_extra_bf16=tokens_priv_extra_bf16,
        events_u32=events_u32,
        event_lens=event_lens,
        chosen_desc_i8=chosen_desc,
        u4=u4,
        skip_belief_heads=True,
        emit_regret_head=rl_cfg.regret_head,
        kernel_ops=kernel_ops,
    )
    assert out.action_logits is not None and out.q_rank4_logits is not None

    # Chosen-action DistQ-Rank4 CE + scalar Q_u MSE (denominator = B!)
    q_u_ch = out.action_logits                          # [B]
    q_rk4_ch = out.q_rank4_logits                       # [B, 4]
    y_hero_rk4 = rank4_soft_tgt[:, 0, :]                # [B, 4] acting seat rel=0
    qsum = jnp.sum(y_hero_rk4, axis=-1, keepdims=True)
    y_norm = jnp.where(qsum > 0.5, y_hero_rk4 / jnp.maximum(qsum, 1.0e-30), 0.0)
    log_pq = jax.nn.log_softmax(q_rk4_ch, axis=-1)
    l_q_ce = jnp.sum(jnp.where(qsum[:, 0] > 0.5, -jnp.sum(y_norm * log_pq, axis=-1), 0.0)) / float(B)

    err = q_u_ch - lax.stop_gradient(returns.astype(jnp.float32))
    l_q_mse = 0.5 * jnp.mean(err * err)

    # PrivQCritic ValueHead enforces rank4_weight floor of 1.0 (v72_rl_trainer.cu:3379)!
    crit_rk4_w = max(rl_cfg.rank4_weight, 1.0)
    l_v_rk4 = rank4_soft_ce_loss(out.rank4_logits, rank4_soft_tgt)
    l_v_hlg = hlgauss_ce_loss(out.hlgauss_logits, hlgauss_tgt, hlgauss_mask)

    total_loss = (
        rl_cfg.q_rk4_weight * l_q_ce
        + rl_cfg.q_mse_weight * l_q_mse
        + crit_rk4_w * l_v_rk4
        + rl_cfg.hlgauss_weight * l_v_hlg
    )
    aux = {
        "loss_critic": total_loss,
        "q_act_rk4_ce": l_q_ce,
        "q_mse": l_q_mse,
        "v_rk4_ce": l_v_rk4,
        "v_hlg_ce": l_v_hlg,
    }
    return total_loss, aux


def privq_tv_loss(
    privq_params: ParamsDict,
    cfg: V72ModelConfig,
    rl_cfg: V72RlConfig,
    *,
    tokens_priv_bf16: jax.Array,   # [B, 39, 104] bf16 OR [B, 39, 96] when tokens_priv_extra_bf16 is given
    tokens_priv_extra_bf16: jax.Array | None = None,  # optional [B, 39, 8] bf16 split-stem fast path
    events_u32: jax.Array,         # [B, 72] u32
    event_lens: jax.Array,         # [B] i32
    chosen_desc_i8: jax.Array,     # [B, 16] i8
    term_returns: jax.Array,       # [B] f32 (exact terminal u4[rank_rel0])
    term_rank4_onehot: jax.Array,  # [B, 4, 4] f32 (exact terminal 1-hot per relative seat)
    u4: jax.Array,                 # [4] f32
    kernel_ops: dict | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Commit-D.1 + E Delayed Terminal-Verified Critic loss (zero-bootstrap ground truth)."""
    out = forward_model(
        privq_params,
        cfg,
        tokens_priv_bf16,
        tokens_priv_extra_bf16=tokens_priv_extra_bf16,
        events_u32=events_u32,
        event_lens=event_lens,
        chosen_desc_i8=chosen_desc_i8,
        u4=u4,
        skip_belief_heads=True,
        emit_regret_head=False,
        kernel_ops=kernel_ops,
    )
    assert out.action_logits is not None and out.q_rank4_logits is not None
    y_hero = term_rank4_onehot[:, 0, :]  # [B, 4]
    log_pq = jax.nn.log_softmax(out.q_rank4_logits, axis=-1)
    l_q_ce = -jnp.mean(jnp.sum(y_hero * log_pq, axis=-1))

    err = out.action_logits - lax.stop_gradient(term_returns.astype(jnp.float32))
    l_q_mse = 0.5 * jnp.mean(err * err)

    crit_rk4_w = max(rl_cfg.rank4_weight, 1.0)
    l_v_rk4 = rank4_soft_ce_loss(out.rank4_logits, term_rank4_onehot)
    total_loss = rl_cfg.q_rk4_weight * l_q_ce + rl_cfg.q_mse_weight * l_q_mse + crit_rk4_w * l_v_rk4
    aux = {
        "tv_q_mse": l_q_mse,
        "tv_q_rk4_ce": l_q_ce,
        "tv_v_rk4_ce": l_v_rk4,
    }
    return total_loss, aux


def privq_fork_pair_loss(
    privq_params: ParamsDict,
    cfg: V72ModelConfig,
    rl_cfg: V72RlConfig,
    *,
    tokens_priv_bf16: jax.Array,   # [P, 39, 104] bf16 OR [P, 39, 96] when tokens_priv_extra_bf16 is given
    tokens_priv_extra_bf16: jax.Array | None = None,  # optional [P, 39, 8] bf16 split-stem fast path
    events_u32: jax.Array,         # [P, 72] u32
    event_lens: jax.Array,         # [P] i32
    desc_ch_i8: jax.Array,         # [P, 16] i8
    desc_alt_i8: jax.Array,        # [P, 16] i8
    dg_target: jax.Array,          # [P] f32 (G_alt - G_ch from paired CRN continuation)
    valid_pair: jax.Array,         # [P] bool (lc >= 2 & alt != ch)
    unif_mask: jax.Array,          # [P] bool (unbiased calibration subset)
    u4: jax.Array,                 # [4] f32
    kernel_ops: dict | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Commit-B + E paired CRN counterfactual fork differential loss on PrivQCritic."""
    from .model import backbone_forward, edit_scorer_chosen_forward

    enc = backbone_forward(
        privq_params,
        cfg,
        tokens_priv_bf16,
        events_u32=events_u32,
        event_lens=event_lens,
        tokens_priv_extra_bf16=tokens_priv_extra_bf16,
        kernel_ops=kernel_ops,
    )
    chosen_fn = (kernel_ops or {}).get("edit_scorer_chosen") or edit_scorer_chosen_forward
    q_ch, _, _ = chosen_fn(privq_params, cfg, enc, desc_ch_i8, u4=u4)
    q_alt, _, _ = chosen_fn(privq_params, cfg, enc, desc_alt_i8, u4=u4)

    pred_d = q_alt - q_ch
    targ_d = lax.stop_gradient(dg_target.astype(jnp.float32))
    diff = pred_d - targ_d
    # Smooth Huber(delta=2.0) prevents outlier fork blowup while matching MSE near 0
    abs_d = jnp.abs(diff)
    huber = jnp.where(abs_d <= 2.0, 0.5 * diff * diff, 2.0 * (abs_d - 1.0))

    vp = valid_pair.astype(jnp.float32)
    n_vp = jnp.maximum(jnp.sum(vp), 1.0)
    loss_fork = jnp.sum(huber * vp) / n_vp

    # Unbiased calibration telemetry on uniform pairs + strategic subset telemetry
    um = (valid_pair & unif_mask).astype(jnp.float32)
    sm = (valid_pair & (~unif_mask)).astype(jnp.float32)
    nz_targ = um * (jnp.abs(targ_d) > 1.0e-4).astype(jnp.float32)
    nz_strat = sm * (jnp.abs(targ_d) > 1.0e-4).astype(jnp.float32)
    sign_ok = ((pred_d * targ_d) > 0.0).astype(jnp.float32)
    sign_acc = jnp.sum(sign_ok * nz_targ) / jnp.maximum(jnp.sum(nz_targ), 1.0)
    strat_sign_acc = jnp.sum(sign_ok * nz_strat) / jnp.maximum(jnp.sum(nz_strat), 1.0)
    num_sl = jnp.sum(pred_d * targ_d * um)
    den_sl = jnp.sum(pred_d * pred_d * um)
    slope = jnp.where(den_sl > 1.0e-6, num_sl / jnp.maximum(den_sl, 1.0e-12), 0.0)
    aux = {
        "fork_loss": loss_fork,
        "fork_sign_acc": sign_acc,
        "strat_fork_sign_acc": strat_sign_acc,
        "fork_gap_slope": slope,
        "fork_valid_n": jnp.sum(vp),
        "fork_unif_valid": jnp.sum(um),
        "fork_strat_valid": jnp.sum(sm),
    }
    return loss_fork, aux
