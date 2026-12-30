"""Hydra 7.1.1 Edit Scorer candidate decoding and factored/direct scoring paths."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.ext.hydra711.backbone import _bmm_nn, _linear, _rmsnorm
from hydra3_tpu.ext.hydra711.weights import (
    V71_ACTION_KIND_COUNT,
    V71_MATCH_TOKEN,
    V71_SCALAR_FLAG_COUNT,
    V71_SEAT_TOKENS,
    V71_SELF_SEAT_TOKEN,
    V71_TILE_FACES,
    Hydra711Params,
)


def _decode_v71_descriptors(
    cands_i32: jax.Array,
    own_cnt: jax.Array,
    own_red: jax.Array,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
]:
    """Decode `[B, K, 16]` i32 v7.1 descriptors matching `scorer_softcap.cu:48-124` bit-for-bit."""
    kind = jnp.clip(cands_i32[:, :, 1], 0, V71_ACTION_KIND_COUNT - 1)
    src_raw = cands_i32[:, :, 2]
    src_ok = (src_raw >= 0) & (src_raw < V71_SEAT_TOKENS)
    src_safe = jnp.clip(src_raw, 0, V71_SEAT_TOKENS - 1)

    pri_raw = cands_i32[:, :, 3]
    pri_ok = (pri_raw >= 0) & (pri_raw < V71_TILE_FACES)
    pri_safe = jnp.clip(pri_raw, 0, V71_TILE_FACES - 1)

    rem = cands_i32[:, :, 7:11]  # [B, K, 4]
    rem_ok = (rem >= 0) & (rem < V71_TILE_FACES)
    rem_safe = jnp.clip(rem, 0, V71_TILE_FACES - 1)
    rem_red = (cands_i32[:, :, 11:15] > 0) & rem_ok

    # 14 scalar flags (scorer_softcap.cu:57-76)
    f0 = (pri_ok & (cands_i32[:, :, 4] > 0)).astype(jnp.float32)
    f1 = (cands_i32[:, :, 5] > 0).astype(jnp.float32)
    f2 = (cands_i32[:, :, 6] > 0).astype(jnp.float32)
    f3 = (cands_i32[:, :, 15] > 0).astype(jnp.float32)
    f4 = src_ok.astype(jnp.float32)
    f5 = pri_ok.astype(jnp.float32)
    flags_14 = jnp.concatenate(
        [
            jnp.stack([f0, f1, f2, f3, f4, f5], axis=-1),
            rem_ok.astype(jnp.float32),
            rem_red.astype(jnp.float32),
        ],
        axis=-1,
    )  # [B, K, 14]

    # Unique removed tile face deduplication matching next_unique_edit_face_v71
    eq_ij = (
        rem_ok[:, :, :, None] & rem_ok[:, :, None, :] & (rem[:, :, :, None] == rem[:, :, None, :])
    )
    earlier = jnp.tril(jnp.ones((4, 4), dtype=jnp.bool_), k=-1)
    is_dup = jnp.any(eq_ij & earlier[None, None, :, :], axis=-1)
    is_first = (rem_ok & (~is_dup)).astype(jnp.float32)  # [B, K, 4]

    cnt = jnp.sum(eq_ij.astype(jnp.float32), axis=-1)
    rsum = jnp.sum((eq_ij & rem_red[:, :, None, :]).astype(jnp.float32), axis=-1)

    # Zero-gather one-hot lookup replaces TPU gather_fusion on own_cnt/own_red bit-for-bit.
    oh_rem = jax.nn.one_hot(rem_safe, V71_TILE_FACES, dtype=jnp.float32)  # [B, K, 4, 34]
    own_cr = jnp.stack([own_cnt, own_red], axis=-1)  # [B, 34, 2]
    bcr = lax.dot_general(
        oh_rem,
        own_cr,
        dimension_numbers=(((3,), (1,)), ((0,), (0,))),
        precision=lax.Precision.HIGHEST,
        preferred_element_type=jnp.float32,
    )  # [B, K, 4, 2]
    bc = bcr[:, :, :, 0]
    br = bcr[:, :, :, 1]
    ac = jnp.clip(bc - cnt, 0.0, 4.0)
    ar = jnp.clip(br - rsum, 0.0, 1.0)

    w0 = (cnt * jnp.float32(0.25)) * is_first
    w1 = (bc * jnp.float32(0.25)) * is_first
    w2 = (ac * jnp.float32(0.25)) * is_first
    w3 = br * is_first
    w4 = ar * is_first
    return (
        kind,
        src_safe,
        src_ok,
        pri_safe,
        pri_ok,
        rem_safe,
        oh_rem,
        flags_14,
        (w0, w1, w2, w3, w4),
    )


def _score_candidates_factored(
    params: Hydra711Params,
    enc_final: jax.Array,
    tokens_f32: jax.Array,
    cands_i32: jax.Array,
    prec: str,
    logit_softcap: float,
    rms_eps: float,
) -> jax.Array:
    """Zero-gather dense MXU Cleaned v7.1 Edit Scorer (`<= 10%` SOL on TPU v6e-1)."""
    W = enc_final.shape[-1]
    own_cnt = jnp.clip(tokens_f32[:, :V71_TILE_FACES, 0], 0.0, 4.0)
    own_red = jnp.clip(tokens_f32[:, :V71_TILE_FACES, 1], 0.0, 1.0)

    kind, src_safe, src_ok, pri_safe, pri_ok, _rem_safe, oh_rem, flags_14, edit_ws = (
        _decode_v71_descriptors(cands_i32, own_cnt, own_red)
    )

    tiles = enc_final[:, :V71_TILE_FACES, :]  # [B, 34, W]
    seats = enc_final[
        :, V71_SELF_SEAT_TOKEN : V71_SELF_SEAT_TOKEN + V71_SEAT_TOKENS, :
    ]  # [B, 4, W]
    h_self = enc_final[:, V71_SELF_SEAT_TOKEN, :]  # [B, W]
    h_match = enc_final[:, V71_MATCH_TOKEN, :]  # [B, W]

    # Split edit0_w [W, 6W] -> 5 tile blocks + 1 self/flag block; desc_w [W, 4W] -> 4 blocks.
    ew_0_4 = params.edit0_w[:, : 5 * W].reshape(W, 5, W).transpose(1, 0, 2).reshape(5 * W, W)
    ew5 = params.edit0_w[:, 5 * W :]  # [W, W]
    dw0 = params.desc_w[:, 0:W]
    dw1 = params.desc_w[:, W : 2 * W]
    dw2 = params.desc_w[:, 2 * W : 3 * W]
    dw3 = params.desc_w[:, 3 * W : 4 * W]

    # Zero-transpose row-major tile projections: [B, 34, 5*W] -> [B, 170, W] (no 356 MiB transpose!).
    tiles_ew_170 = _linear(tiles, ew_0_4, None, prec).reshape(tiles.shape[0], 5 * V71_TILE_FACES, W)
    tiles_dw1 = _linear(tiles, dw1, None, prec)  # [B, 34, W]

    w_edit_stack = jnp.stack(edit_ws, axis=2)  # [B, K, 5, 4]
    w_edit_170 = jnp.einsum(
        "bkmi,bkif->bkfm",
        w_edit_stack,
        oh_rem,
        precision=lax.Precision.HIGHEST,
    ).reshape(tiles.shape[0], cands_i32.shape[1], 5 * V71_TILE_FACES)  # [B, K, 170]
    edit0_tiles = _bmm_nn(w_edit_170, tiles_ew_170, prec)
    h_self_ew5 = _linear(h_self, ew5, None, prec)  # [B, W]
    flags_ew5 = _linear(flags_14, ew5[:, :V71_SCALAR_FLAG_COUNT], None, prec)  # [B, K, W]
    edit0_out = (
        edit0_tiles + h_self_ew5[:, None, :] + flags_ew5 + params.edit0_b.astype(jnp.float32)
    )
    edit_h = jax.nn.gelu(edit0_out, approximate=False)
    edit_out = _linear(edit_h, params.edit2_w, None, prec)

    # Zero-gather desc projection: kind_emb (13) + tiles (34) + seats (4) + null_tile + h_match
    kind_dw0 = _linear(params.kind_emb, dw0, None, prec)  # [13, W]
    d0_out = _linear(
        jax.nn.one_hot(kind, V71_ACTION_KIND_COUNT, dtype=jnp.float32), kind_dw0.T, None, prec
    )
    seats_dw2 = _linear(seats, dw2, None, prec)  # [B, 4, W]
    state_38 = jnp.concatenate([tiles_dw1, seats_dw2], axis=1)  # [B, 38, W]
    m_pri = (
        jax.nn.one_hot(pri_safe, V71_TILE_FACES, dtype=jnp.float32)
        * pri_ok.astype(jnp.float32)[..., None]
    )
    m_src = (
        jax.nn.one_hot(src_safe, V71_SEAT_TOKENS, dtype=jnp.float32)
        * src_ok.astype(jnp.float32)[..., None]
    )
    d12_out = _bmm_nn(jnp.concatenate([m_pri, m_src], axis=-1), state_38, prec)
    null_dw1 = _linear(params.null_tile[None, :], dw1, None, prec)[0]  # [W]
    h_match_dw3 = _linear(h_match, dw3, None, prec)  # [B, W]
    desc_out = (
        d0_out
        + d12_out
        + (~pri_ok).astype(jnp.float32)[..., None] * null_dw1[None, None, :]
        + h_match_dw3[:, None, :]
        + params.desc_b.astype(jnp.float32)
    )

    score_n0 = _rmsnorm(desc_out + edit_out, None, rms_eps)
    score_h1 = jax.nn.gelu(
        _linear(score_n0, params.score1_w, params.score1_b, prec), approximate=False
    )
    h1_rstd = lax.rsqrt(jnp.mean(score_h1 * score_h1, axis=-1) + jnp.float32(rms_eps))
    z_raw = (
        jnp.einsum(
            "bkw,w->bk",
            score_h1,
            params.score3_w.astype(jnp.float32),
            precision=lax.Precision.HIGHEST,
        )
        * h1_rstd
    )
    if logit_softcap > 0.0:
        cap = jnp.float32(logit_softcap)
        return cap * jnp.tanh(z_raw / cap)
    return z_raw


def _score_candidates_direct(
    params: Hydra711Params,
    enc_final: jax.Array,
    tokens_f32: jax.Array,
    cands_i32: jax.Array,
    prec: str,
    logit_softcap: float,
    rms_eps: float,
) -> jax.Array:
    """Direct-gather reference Cleaned v7.1 Edit Scorer matching `scorer_softcap.cu` literally."""
    B, K, _ = cands_i32.shape
    W = enc_final.shape[-1]
    own_cnt = jnp.clip(tokens_f32[:, :V71_TILE_FACES, 0], 0.0, 4.0)
    own_red = jnp.clip(tokens_f32[:, :V71_TILE_FACES, 1], 0.0, 1.0)

    kind, src_safe, src_ok, pri_safe, pri_ok, rem_safe, _oh_rem, flags_14, edit_ws = (
        _decode_v71_descriptors(cands_i32, own_cnt, own_red)
    )

    tiles = enc_final[:, :V71_TILE_FACES, :]
    seats = enc_final[:, V71_SELF_SEAT_TOKEN : V71_SELF_SEAT_TOKEN + V71_SEAT_TOKENS, :]
    h_self = enc_final[:, V71_SELF_SEAT_TOKEN, :]
    h_match = enc_final[:, V71_MATCH_TOKEN, :]

    b_idx = jnp.arange(B, dtype=jnp.int32)[:, None]
    d0 = params.kind_emb.astype(jnp.float32)[kind]
    d1_tok = tiles[b_idx, pri_safe]
    d1 = jnp.where(pri_ok[..., None], d1_tok, params.null_tile.astype(jnp.float32)[None, None, :])
    d2 = jnp.where(src_ok[..., None], seats[b_idx, src_safe], jnp.float32(0.0))
    d3 = jnp.broadcast_to(h_match[:, None, :], (B, K, W))
    desc_in = jnp.concatenate([d0, d1, d2, d3], axis=-1)

    b_idx4 = jnp.arange(B, dtype=jnp.int32)[:, None, None]
    rem_h = tiles[b_idx4, rem_safe]  # [B, K, 4, W]
    e_list = [
        jnp.einsum("bki,bkiw->bkw", wm, rem_h, precision=lax.Precision.HIGHEST) for wm in edit_ws
    ]
    flags_pad = jnp.pad(flags_14, ((0, 0), (0, 0), (0, W - V71_SCALAR_FLAG_COUNT)))
    e5 = h_self[:, None, :] + flags_pad
    edit_in = jnp.concatenate([*e_list, e5], axis=-1)

    edit_h = jax.nn.gelu(_linear(edit_in, params.edit0_w, params.edit0_b, prec), approximate=False)
    edit_out = _linear(edit_h, params.edit2_w, None, prec)
    desc_out = _linear(desc_in, params.desc_w, params.desc_b, prec)

    score_n0 = _rmsnorm(desc_out + edit_out, None, rms_eps)
    score_h1 = jax.nn.gelu(
        _linear(score_n0, params.score1_w, params.score1_b, prec), approximate=False
    )
    h1_rstd = lax.rsqrt(jnp.mean(score_h1 * score_h1, axis=-1) + jnp.float32(rms_eps))
    z_raw = (
        jnp.einsum(
            "bkw,w->bk",
            score_h1,
            params.score3_w.astype(jnp.float32),
            precision=lax.Precision.HIGHEST,
        )
        * h1_rstd
    )
    if logit_softcap > 0.0:
        cap = jnp.float32(logit_softcap)
        return cap * jnp.tanh(z_raw / cap)
    return z_raw
