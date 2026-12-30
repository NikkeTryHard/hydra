"""Belief probe model constants, head math, and exact scoring losses."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

ParamsDict = dict[str, jax.Array]
FORBIDDEN_EVAL_SEEDS: frozenset[int] = frozenset((81000, 91000))
B1_KEYS = ("belief.w_b1_seat", "belief.w_b1_tile", "belief.w_b1_red5", "belief.b1_bias")
B2_KEYS = ("belief.w_b2_wait", "belief.b_b2_wait", "belief.w_b2_danger", "belief.b_b2_danger")
TIER_KEYS = ("belief.w_b2_tier", "belief.b_b2_tier")
BELIEF_KEYS = B1_KEYS + B2_KEYS
TENPAI_STRATA = ("all", "m=0", "m=1", "m=2", "m>=3", "riichi")
_ARMS = ("arm1_control", "arm2_bce", "arm3_nwm")
_TIER_ARM = "arm4_tier"
_OOD_TYPES = ("", "mortal0308", "epsilon760", "hydra711", "v72")
_BELIEF_RANK = 128
TIER_INIT_BIAS = -5.5
DEFAULT_TIER_MEAN_PTS = (0.0, 2000.0, 5200.0, 10000.0)


def u64_to_u32_pair_np(bits_u64: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(bits_u64, dtype=np.uint64)
    return a.view(np.uint32).reshape(*a.shape, 2)


def _unpack_bits(bits: Any) -> jax.Array:
    if isinstance(bits, np.ndarray) and bits.dtype == np.uint64:
        bits = u64_to_u32_pair_np(bits)
    a = jnp.asarray(bits)
    if a.ndim >= 1 and a.shape[-1] == 34:
        return (a.astype(jnp.float32) > 0.5).astype(jnp.float32)
    b32 = jnp.arange(32, dtype=jnp.uint32)[None, None, :]
    if a.ndim == 3 and a.shape[-1] == 2:
        b2 = jnp.arange(2, dtype=jnp.uint32)[None, None, :]
        lo = (((a[..., 0].astype(jnp.uint32)[..., None] >> b32) & 1) != 0).astype(jnp.float32)
        hi = (((a[..., 1].astype(jnp.uint32)[..., None] >> b2) & 1) != 0).astype(jnp.float32)
        return jnp.concatenate([lo, hi], axis=-1)
    if a.dtype == jnp.uint64:
        b34 = jnp.arange(34, dtype=jnp.uint64)[None, None, :]
        return (((a[..., None] >> b34) & jnp.uint64(1)) != 0).astype(jnp.float32)
    lo = (((a.astype(jnp.uint32)[..., None] >> b32) & 1) != 0).astype(jnp.float32)
    return jnp.concatenate([lo, jnp.zeros((*a.shape, 2), jnp.float32)], axis=-1)


def nwm_target_from_wait_bits(wait_bits_u64_b3: Any) -> tuple[jax.Array, jax.Array]:
    """Return `(y_f [B,3,34], y_empty [B,3])` normalized wait mass targets."""
    wm = _unpack_bits(wait_bits_u64_b3)
    cnt = jnp.sum(wm, axis=-1)
    rdy = cnt > 0.0
    yf = jnp.where(rdy[..., None], wm / jnp.maximum(cnt[..., None], jnp.float32(1.0)), 0.0)
    return yf, jnp.float32(1.0) - rdy.astype(jnp.float32)


def nwm_probs_from_logits(z_b3x34: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return `(q_f, p_tenpai, q_cond)` over ALL 34 faces (`z_empty=0`, never genbutsu-masked)."""
    z = z_b3x34.astype(jnp.float32)
    lse = jax.nn.logsumexp(z, axis=-1)
    log_z = jnp.logaddexp(jnp.float32(0.0), lse)
    return jnp.exp(z - log_z[..., None]), jax.nn.sigmoid(lse), jax.nn.softmax(z, axis=-1)


def nwm_loss_from_logits(z: jax.Array, bits: Any, mask: jax.Array | None = None) -> jax.Array:
    """Exact 34-logit NWM proper-scoring cross-entropy (`z_empty=0`, 0 extra params)."""
    yf, _ = nwm_target_from_wait_bits(bits)
    zf = z.astype(jnp.float32)
    loss = jnp.logaddexp(jnp.float32(0.0), jax.nn.logsumexp(zf, axis=-1)) - jnp.sum(yf * zf, -1)
    if mask is None:
        return jnp.mean(loss)
    w = jnp.maximum(mask.astype(jnp.float32), jnp.float32(0.0))
    wt = jnp.sum(w)
    inv = jnp.where(wt > 0.0, 1.0 / jnp.maximum(wt * float(loss.shape[1]), 1.0e-30), 0.0)
    return jnp.sum(loss * w[:, None]) * inv


def bce_belief_loss(
    logits: jax.Array, bits: Any, mask: jax.Array | None = None, pos_weight: float = 4.0
) -> jax.Array:
    """Exact weighted elementwise BCE matching `hydra3_tpu.rl_loss.bce_with_logits_mean`."""
    x, y, pw = logits.astype(jnp.float32), _unpack_bits(bits), float(pos_weight)
    if abs(pw - 1.0) <= 1.0e-7:
        loss = jax.nn.softplus(x) - x * y
    else:
        loss = (jnp.float32(pw) * y) * jax.nn.softplus(-x) + (1.0 - y) * jax.nn.softplus(x)
    if mask is None:
        return jnp.mean(loss)
    w = jnp.maximum(mask.astype(jnp.float32), jnp.float32(0.0))
    wt = jnp.sum(w)
    scale = float(loss.shape[1] * loss.shape[2])
    return jnp.sum(loss * w[:, None, None]) * jnp.where(
        wt > 0.0, 1.0 / jnp.maximum(wt * scale, 1.0e-30), 0.0
    )


def b1_kl_loss(b1_logits: jax.Array, b1_u8: jax.Array, mask: jax.Array | None = None) -> jax.Array:
    """Exact B1_CD1 generalized KL matching `hydra3_tpu.model.b1_cd1_fused_kl_loss`."""
    t = b1_u8.astype(jnp.float32)
    if mask is not None:
        t = jnp.where((mask.astype(jnp.float32) > 0.0)[:, None, None], t, 0.0)
    rs, cs = jnp.sum(t, axis=-1), jnp.sum(t, axis=-2)
    try:
        from hydra3_tpu.model import b1_cd1_fused_kl_loss

        return b1_cd1_fused_kl_loss(b1_logits, t, rs, cs, valid_mask=mask)
    except ImportError:
        log_r = jnp.where(rs > 0.0, jnp.log(jnp.maximum(rs, 1.0e-30)), -30.0)
        log_c = jnp.where(cs > 0.0, jnp.log(jnp.maximum(cs, 1.0e-30)), -30.0)
        lg = b1_logits.astype(jnp.float32)
        u = jnp.zeros_like(rs)
        v = jnp.zeros_like(cs)
        for _ in range(20):
            u = jnp.where(rs > 0.0, log_r - jax.nn.logsumexp(lg + v[:, None, :], axis=-1), -30.0)
            v = jnp.where(cs > 0.0, log_c - jax.nn.logsumexp(lg + u[:, :, None], axis=-2), -30.0)
        p = jnp.where(
            (rs[:, :, None] > 0.0) & (cs[:, None, :] > 0.0),
            jnp.exp(jnp.clip(lg + u[:, :, None] + v[:, None, :], -60.0, 20.0)),
            0.0,
        )
        kl = jnp.sum(
            jnp.where(t > 0.0, t * jnp.log(jnp.maximum(t, 1.0e-30) / jnp.maximum(p, 1.0e-30)), 0.0)
            - t
            + p,
            axis=(-2, -1),
        )
        n_tot = jnp.sum(rs, axis=-1)
        m = (n_tot > 0.0).astype(jnp.float32)
        if mask is not None:
            m = m * (mask.astype(jnp.float32) > 0.0).astype(jnp.float32)
        return jnp.sum(m * kl / jnp.maximum(n_tot, 1.0)) / jnp.maximum(jnp.sum(m), 1.0)


def bce_tenpai_and_cond_from_logits(z: jax.Array, bias: float = 0.0) -> tuple[jax.Array, jax.Array]:
    """Calibrated BCE noisy-OR `1 - prod(1 - sigmoid(z + bias))` and normalized wait probs."""
    zc = z.astype(jnp.float32) + jnp.float32(bias)
    pf, pt = jax.nn.sigmoid(zc), -jnp.expm1(-jnp.sum(jax.nn.softplus(zc), axis=-1))
    ps = jnp.sum(pf, axis=-1, keepdims=True)
    return pt, jnp.where(ps > 1.0e-12, pf / jnp.maximum(ps, 1.0e-12), jnp.float32(1.0 / 34.0))


def init_tier_head_params(width: int, *, init_bias: float = TIER_INIT_BIAS) -> ParamsDict:
    """Initialize opt-in Arm-4 anchored 3x34x4 base-point tier head (`9*W + 9` params)."""
    w_i = int(width)
    return {
        "belief.w_b2_tier": jnp.zeros((9, w_i), dtype=jnp.float32),
        "belief.b_b2_tier": jnp.full((9,), float(init_bias), dtype=jnp.float32),
    }


def tier_head_forward(tp: ParamsDict, enc: jax.Array) -> jax.Array:
    """Project frozen tile tokens `enc[:, 0:34, :]` to `[B, 3, 34, 3]` non-zero tier logits."""
    tiles = enc[:, 0:34, :].astype(jnp.bfloat16)
    w_tier = tp["belief.w_b2_tier"].astype(jnp.bfloat16)
    t_out = lax.dot_general(
        tiles, w_tier, (((2,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )
    t_out = t_out + tp["belief.b_b2_tier"].astype(jnp.float32)[None, None, :]
    return jnp.swapaxes(t_out.reshape(int(enc.shape[0]), 34, 3, 3), 1, 2)


def tier_probs_from_logits(z_b334: jax.Array) -> jax.Array:
    """Exact 4-class anchored softmax `[..., 4]` with tier-0 logit anchored at `z_0 = 0`."""
    z = z_b334.astype(jnp.float32)
    z0 = jnp.zeros((*z.shape[:-1], 1), dtype=jnp.float32)
    return jax.nn.softmax(jnp.concatenate([z0, z], axis=-1), axis=-1)


def tier_anchored_ce_loss(
    z_b334: jax.Array, tgt_tier_b334: Any, mask: jax.Array | None = None
) -> jax.Array:
    """Exact 4-class anchored cross-entropy (`z_0 = 0`) for `z [B,3,34,3]` & `tgt in {0..3}`."""
    z = z_b334.astype(jnp.float32)
    tgt = jnp.clip(jnp.asarray(tgt_tier_b334, dtype=jnp.int32), 0, 3)
    z0 = jnp.zeros((*z.shape[:-1], 1), dtype=jnp.float32)
    log_p = jax.nn.log_softmax(jnp.concatenate([z0, z], axis=-1), axis=-1)
    per_cell = -jnp.take_along_axis(log_p, tgt[..., None], axis=-1)[..., 0]
    if mask is None:
        return jnp.mean(per_cell)
    w = jnp.maximum(mask.astype(jnp.float32), jnp.float32(0.0))
    wt = jnp.sum(w)
    scale = float(per_cell.shape[1] * per_cell.shape[2])
    return jnp.sum(per_cell * w[:, None, None]) * jnp.where(
        wt > 0.0, 1.0 / jnp.maximum(wt * scale, 1.0e-30), 0.0
    )


def expected_ron_pts_from_tier_probs(q_b3344: jax.Array, tier_mean_pts: Any) -> jax.Array:
    """Compute `E[pts | I] = sum_{m=1}^3 q_m * tier_mean_pts[o, m]` -> `[B, 3, 34]`."""
    q_nz = jnp.asarray(q_b3344, dtype=jnp.float32)[..., 1:4]
    pts = jnp.asarray(tier_mean_pts, dtype=jnp.float32)
    pts_nz = pts[..., 1:4] if pts.shape[-1] == 4 else pts
    if pts_nz.ndim == 1:
        pts_b = pts_nz[None, None, None, :]
    elif pts_nz.ndim == 2:
        pts_b = pts_nz[None, :, None, :]
    elif pts_nz.ndim == 3:
        pts_b = pts_nz[:, :, None, :]
    else:
        pts_b = pts_nz
    return jnp.sum(q_nz * pts_b, axis=-1)


def _belief_heads_fwd(
    bp: ParamsDict, enc: jax.Array
) -> tuple[jax.Array, jax.Array | None, jax.Array, jax.Array]:
    try:
        from hydra3_tpu.model import belief_heads_forward

        return belief_heads_forward(bp, enc)
    except ImportError:
        w = int(enc.shape[2])
        tiles, zones = enc[:, 0:34, :].astype(jnp.bfloat16), enc[:, 35:39, :].astype(jnp.bfloat16)
        red5 = jnp.stack([tiles[:, 4], tiles[:, 13], tiles[:, 22]], axis=1)
        w_all = jnp.concatenate(
            [bp["belief.w_b1_tile"], bp["belief.w_b2_wait"], bp["belief.w_b2_danger"]], axis=0
        ).astype(jnp.bfloat16)
        t_out = lax.dot_general(
            tiles, w_all, (((2,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        s_bf = lax.dot_general(
            zones,
            bp["belief.w_b1_seat"].astype(jnp.bfloat16),
            (((2,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)
        w_r5 = bp["belief.w_b1_red5"].astype(jnp.bfloat16).reshape(3, _BELIEF_RANK, w)
        t3_bf = jnp.swapaxes(
            lax.dot_general(
                jnp.swapaxes(red5, 0, 1),
                w_r5,
                (((2,), (2,)), ((0,), (0,))),
                preferred_element_type=jnp.float32,
            ),
            0,
            1,
        ).astype(jnp.bfloat16)
        t37 = jnp.concatenate([t_out[:, :, :_BELIEF_RANK].astype(jnp.bfloat16), t3_bf], axis=1)
        b1_l = (
            lax.dot_general(
                s_bf, t37, (((2,), (2,)), ((0,), (0,))), preferred_element_type=jnp.float32
            )
            / math.sqrt(float(_BELIEF_RANK))
            + bp["belief.b1_bias"].astype(jnp.float32)[None, :, :]
        )
        b2w = (
            jnp.swapaxes(t_out[:, :, _BELIEF_RANK : _BELIEF_RANK + 3], 1, 2)
            + bp["belief.b_b2_wait"].astype(jnp.float32)[None, :, None]
        )
        b2d = (
            jnp.swapaxes(t_out[:, :, _BELIEF_RANK + 3 : _BELIEF_RANK + 6], 1, 2)
            + bp["belief.b_b2_danger"].astype(jnp.float32)[None, :, None]
        )
        return b1_l, None, b2w, b2d
