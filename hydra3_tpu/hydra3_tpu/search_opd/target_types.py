from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .primitives import (
    _NEG_INF_MASK,
    DESC_COL_DRAWN_DISCARD,
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    DESC_COL_PRIMARY_RED,
    KIND_DISCARD,
    KIND_RIICHI_DISCARD,
    KIND_TSUMOGIRI,
)


class PurifiedSearchTarget(NamedTuple):
    """Output bundle of Design-C search reduction, Obscuro purification, and God Equation."""

    sigma_star: jax.Array
    q_completed: jax.Array
    q_bar_0: jax.Array
    v_god: jax.Array
    v_clairvoyant: jax.Array
    delta_jensen: jax.Array
    z_crn: jax.Array
    gamma_purif: jax.Array
    w_surp: jax.Array
    best_idx: jax.Array
    override_mask: jax.Array
    guard_rejected: jax.Array
    dq_gain: jax.Array


def _soft_value_star(
    q_vals: jax.Array, prior_mix: jax.Array, act_ok: jax.Array, tb_bc: jax.Array
) -> jax.Array:
    """Exact Dual-KL variational value `V_{tau,beta}^*(Q) = tb * logsumexp(prior_mix + Q / tb)`."""
    sc = jnp.where(act_ok, prior_mix + q_vals / tb_bc, jnp.float32(_NEG_INF_MASK))
    mx = jnp.max(sc, axis=-1, keepdims=True)
    se = jnp.sum(jnp.where(act_ok, jnp.exp(jnp.maximum(sc - mx, -80.0)), 0.0), axis=-1)
    return jnp.where(
        jnp.any(act_ok, axis=-1),
        tb_bc[..., 0] * (mx[..., 0] + jnp.log(jnp.maximum(se, 1.0e-30))),
        0.0,
    )


def _pairwise_discard_twins(
    desc_bk: jax.Array, act_ok: jax.Array, lg: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Return `(is_twin_ij [G, K, K], is_dup_twin [G, K])` collapsing `(DISCARD, TSUMOGIRI)` and Fused-Riichi twins."""
    k_max = int(act_ok.shape[-1])
    kind = desc_bk[:, :, DESC_COL_KIND].astype(jnp.int32)
    face = desc_bk[:, :, DESC_COL_PRIMARY_FACE].astype(jnp.int32)
    red = desc_bk[:, :, DESC_COL_PRIMARY_RED].astype(jnp.int32)
    from_draw = desc_bk[:, :, DESC_COL_DRAWN_DISCARD].astype(jnp.int32)
    opp_kind = ((kind[:, :, None] == KIND_DISCARD) & (kind[:, None, :] == KIND_TSUMOGIRI)) | (
        (kind[:, :, None] == KIND_TSUMOGIRI) & (kind[:, None, :] == KIND_DISCARD)
    )
    opp_riichi_twin = (
        (kind[:, :, None] == KIND_RIICHI_DISCARD)
        & (kind[:, None, :] == KIND_RIICHI_DISCARD)
        & (
            ((from_draw[:, :, None] == 0) & (from_draw[:, None, :] == 1))
            | ((from_draw[:, :, None] == 1) & (from_draw[:, None, :] == 0))
        )
    )
    same_tile = (
        (face[:, :, None] >= 0)
        & (face[:, :, None] == face[:, None, :])
        & (red[:, :, None] == red[:, None, :])
    )
    is_twin_ij = act_ok[:, :, None] & act_ok[:, None, :] & (opp_kind | opp_riichi_twin) & same_tile
    idx_k = jnp.arange(k_max, dtype=jnp.int32)
    other_beats = (lg[:, None, :] > lg[:, :, None]) | (
        (lg[:, None, :] == lg[:, :, None]) & (idx_k[None, None, :] < idx_k[None, :, None])
    )
    is_dup_twin = jnp.any(is_twin_ij & other_beats, axis=-1)
    return is_twin_ij, is_dup_twin


def _merge_twin_logits(
    logits: jax.Array,
    is_twin_ij: jax.Array,
    act_canon: jax.Array,
    is_dup_twin: jax.Array,
) -> jax.Array:
    """Merge each dropped `(DISCARD, TSUMOGIRI)` twin's logit mass onto its surviving slot."""
    dup_match = is_twin_ij & act_canon[:, :, None] & is_dup_twin[:, None, :]
    has_dup = jnp.any(dup_match, axis=-1)
    dup_idx = jnp.argmax(dup_match.astype(jnp.int32), axis=-1)
    dup_lg = jnp.take_along_axis(logits, dup_idx, axis=-1)
    safe_dup = jnp.where(has_dup, dup_lg, jnp.float32(_NEG_INF_MASK))
    return jnp.where(has_dup, jnp.logaddexp(logits, safe_dup), logits)
