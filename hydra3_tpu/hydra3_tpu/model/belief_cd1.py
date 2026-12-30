from __future__ import annotations

import math
from functools import partial

import jax
import jax.numpy as jnp
from jax import lax

from ..config import BELIEF_RANK, RED5_FACES, SEQ_LEN, V72ModelConfig
from .stem import (
    ParamsDict,
    _bf16,
    _bmm_nt_bf16_to_f32,
    _f32,
    _gemm_bf16,
    _gemm_bf16_to_f32,
    _red5_proj_bf16,
)
from .value_critic import _is_tpu_lowering_target


def _schur_4x4_backward(
    P: jax.Array,
    row_sums: jax.Array,
    col_sums: jax.Array,
    h: jax.Array,
    damp: float = 1.0e-3,
) -> jax.Array:
    """Exact 4x4 weighted-Laplacian Schur-complement VJP on B-minor [4, 37, B] VPU vectors.

    Replaces the 0.22%-fill 6-pass FP32 MXU einsum with an explicit 6-entry symmetric FP32 VPU
    Gram + unrolled 4x4 Cholesky directly over B-minor lanes (100% VPU fill for B >= 128).
    """
    r_4b = jnp.swapaxes(_f32(row_sums), 0, 1)  # [4, B]
    c_37b = jnp.swapaxes(_f32(col_sums), 0, 1)  # [37, B]
    P_437b = jnp.moveaxis(_f32(P), 0, -1)  # [4, 37, B]
    h_437b = jnp.moveaxis(_f32(h), 0, -1)  # [4, 37, B]

    free = (r_4b[:, None, :] > 0.0) & (c_37b[None, :, :] > 0.0)
    w = jnp.where(free, jnp.maximum(P_437b, 0.0), 0.0)  # [4, 37, B]
    u_free = jnp.sum(w, axis=0)  # [37, B]
    inv_u = jnp.where(u_free > 0.0, 1.0 / jnp.maximum(u_free, 1.0e-30), 0.0)

    h_masked = jnp.where(free & (u_free[None, :, :] > 0.0), h_437b, 0.0)
    c = jnp.sum(h_masked, axis=0)  # [37, B]
    w_inv = w * inv_u[None, :, :]  # [4, 37, B]

    # Explicit 6-entry symmetric FP32 VPU Gram: S_ik = -sum_j w_ij w_kj inv_u_j
    w1, w2, w3 = w[1], w[2], w[3]
    wi0, wi1, wi2 = w_inv[0], w_inv[1], w_inv[2]
    s01 = -jnp.sum(wi0 * w1, axis=0)
    s02 = -jnp.sum(wi0 * w2, axis=0)
    s03 = -jnp.sum(wi0 * w3, axis=0)
    s12 = -jnp.sum(wi1 * w2, axis=0)
    s13 = -jnp.sum(wi1 * w3, axis=0)
    s23 = -jnp.sum(wi2 * w3, axis=0)

    d_eps = jnp.float32(max(damp, 1.0e-12))
    s00 = -(s01 + s02 + s03) + d_eps
    s11 = -(s01 + s12 + s13) + d_eps
    s22 = -(s02 + s12 + s23) + d_eps
    s33 = -(s03 + s13 + s23) + d_eps

    # Unrolled 4x4 Cholesky with sqrt(max(x, 1e-30)) pivot clamp (100% VPU B-minor)
    l00 = jnp.sqrt(jnp.maximum(s00, 1.0e-30))
    l10 = s01 / l00
    l20 = s02 / l00
    l30 = s03 / l00

    l11 = jnp.sqrt(jnp.maximum(s11 - l10 * l10, 1.0e-30))
    l21 = (s12 - l20 * l10) / l11
    l31 = (s13 - l30 * l10) / l11

    l22 = jnp.sqrt(jnp.maximum(s22 - l20 * l20 - l21 * l21, 1.0e-30))
    l32 = (s23 - l30 * l20 - l31 * l21) / l22

    l33 = jnp.sqrt(jnp.maximum(s33 - l30 * l30 - l31 * l31 - l32 * l32, 1.0e-30))

    rhs = jnp.sum(-h_masked + w_inv * c[None, :, :], axis=1)  # [4, B]
    y0 = rhs[0] / l00
    y1 = (rhs[1] - l10 * y0) / l11
    y2 = (rhs[2] - l20 * y0 - l21 * y1) / l22
    y3 = (rhs[3] - l30 * y0 - l31 * y1 - l32 * y2) / l33

    mu3 = y3 / l33
    mu2 = (y2 - l32 * mu3) / l22
    mu1 = (y1 - l21 * mu2 - l31 * mu3) / l11
    mu0 = (y0 - l10 * mu1 - l20 * mu2 - l30 * mu3) / l00

    mu_4b = jnp.stack([mu0, mu1, mu2, mu3], axis=0)  # [4, B]
    nu = -(c + jnp.sum(w * mu_4b[:, None, :], axis=0)) * inv_u  # [37, B]
    out_437b = h_masked + w * (mu_4b[:, None, :] + nu[None, :, :])
    return jnp.moveaxis(out_437b, -1, 0)


def _b1_sinkhorn_fwd_impl(
    logits: jax.Array,
    row_sums: jax.Array,
    col_sums: jax.Array,
    max_iters: int = 20,
    eps: float = 1.0e-12,
) -> jax.Array:
    """Exact 20-iter log2-space Sinkhorn-Knopp on B-minor [4, 37, B] (100% VPU fill!)."""
    log2e = jnp.float32(1.4426950408889634)
    r_4b = jnp.swapaxes(_f32(row_sums), 0, 1)  # [4, B]
    c_37b = jnp.swapaxes(_f32(col_sums), 0, 1)  # [37, B]
    act = (r_4b[:, None, :] > 0.0) & (c_37b[None, :, :] > 0.0)  # [4, 37, B]
    log2_r = jnp.log2(jnp.maximum(r_4b, eps))  # [4, B]
    log2_u = jnp.log2(jnp.maximum(c_37b, eps))  # [37, B]
    z = jnp.where(act, jnp.moveaxis(_f32(logits), 0, -1) * log2e, 0.0)

    def _step(_, z_cur: jax.Array) -> jax.Array:
        # Row projection (reduce across 37 tiles; B stays minor!)
        z_rm = jnp.where(act, z_cur, -1.0e30)
        m_r = jnp.max(z_rm, axis=1, keepdims=True)
        s_r = jnp.sum(jnp.where(act, jnp.exp2(z_rm - m_r), 0.0), axis=1, keepdims=True)
        delta_r = log2_r[:, None, :] - (m_r + jnp.log2(jnp.maximum(s_r, eps)))
        z_cur = jnp.where(act, z_cur + delta_r, 0.0)

        # Column projection (reduce across 4 zones; B stays minor!)
        z_cm = jnp.where(act, z_cur, -1.0e30)
        m_c = jnp.max(z_cm, axis=0, keepdims=True)
        s_c = jnp.sum(jnp.where(act, jnp.exp2(z_cm - m_c), 0.0), axis=0, keepdims=True)
        delta_c = log2_u[None, :, :] - (m_c + jnp.log2(jnp.maximum(s_c, eps)))
        z_cur = jnp.where(act, z_cur + delta_c, 0.0)
        return z_cur

    z_final = lax.fori_loop(0, max_iters, _step, z)
    return jnp.moveaxis(jnp.where(act, jnp.exp2(z_final), 0.0), -1, 0)


@jax.custom_vjp
def b1_sinkhorn(logits: jax.Array, row_sums: jax.Array, col_sums: jax.Array) -> jax.Array:
    """Log-Sinkhorn projection with exact 4x4 Schur-complement implicit VJP."""
    return _b1_sinkhorn_fwd_impl(logits, row_sums, col_sums)


def _b1_sinkhorn_fwd(logits: jax.Array, row_sums: jax.Array, col_sums: jax.Array):
    P = _b1_sinkhorn_fwd_impl(logits, row_sums, col_sums)
    return P, (P, row_sums, col_sums)


def _b1_sinkhorn_bwd(res, g_P: jax.Array):
    P, row_sums, col_sums = res
    row_act = row_sums > 0.0
    col_act = col_sums > 0.0
    free = row_act[:, :, None] & col_act[:, None, :]
    w = jnp.where(free, jnp.maximum(P, 0.0), 0.0)
    h = w * _f32(g_P)
    d_logits = _schur_4x4_backward(P, row_sums, col_sums, h, damp=1.0e-3)
    return (d_logits, None, None)


b1_sinkhorn.defvjp(_b1_sinkhorn_fwd, _b1_sinkhorn_bwd)


def _b1_fused_kl_loss(
    logits: jax.Array,
    target_counts: jax.Array,
    row_sums: jax.Array,
    col_sums: jax.Array,
    active_mask: jax.Array,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]:
    P = _b1_sinkhorn_fwd_impl(logits, row_sums, col_sums)
    T = _f32(target_counts)
    n_unseen = jnp.maximum(jnp.sum(_f32(row_sums), axis=-1), 1.0)  # [B]
    m = _f32(active_mask)  # [B] in {0, 1}
    pos_t = T > 0.0
    t_safe = jnp.where(pos_t, T, 1.0)
    p_safe = jnp.maximum(P, 1.0e-30)
    kl = jnp.where(pos_t, t_safe * (jnp.log(t_safe) - jnp.log(p_safe)), 0.0) - T + P
    kl_b = jnp.sum(kl, axis=(-2, -1)) / n_unseen
    loss = jnp.sum(m * kl_b) / jnp.maximum(jnp.sum(m), 1.0)
    return loss, (P, T, row_sums, col_sums, m)


@jax.custom_vjp
def _b1_cd1_fused_kl_loss_impl(
    logits: jax.Array,
    target_counts: jax.Array,
    row_sums: jax.Array,
    col_sums: jax.Array,
    active_mask: jax.Array,
) -> jax.Array:
    return _b1_fused_kl_loss(logits, target_counts, row_sums, col_sums, active_mask)[0]


def _b1_fused_kl_fwd(
    logits: jax.Array,
    target_counts: jax.Array,
    row_sums: jax.Array,
    col_sums: jax.Array,
    active_mask: jax.Array,
):
    return _b1_fused_kl_loss(logits, target_counts, row_sums, col_sums, active_mask)


def _b1_fused_kl_bwd(res, g_loss: jax.Array):
    P, T, row_sums, col_sums, m = res
    n_unseen = jnp.maximum(jnp.sum(_f32(row_sums), axis=-1), 1.0)  # [B]
    denom = jnp.maximum(jnp.sum(m), 1.0)
    scale_b = (_f32(g_loss) * m / (denom * n_unseen))[:, None, None]
    h = -scale_b * T
    d_logits = _schur_4x4_backward(P, row_sums, col_sums, h, damp=1.0e-3)
    return (d_logits, None, None, None, None)


_b1_cd1_fused_kl_loss_impl.defvjp(_b1_fused_kl_fwd, _b1_fused_kl_bwd)


def b1_cd1_fused_kl_loss(
    logits: jax.Array,
    target_counts: jax.Array,
    row_sums: jax.Array,
    col_sums: jax.Array,
    valid_mask: jax.Array | None = None,
) -> jax.Array:
    """Pole-free fused B1_CD1 KL loss + exact Schur-4x4 backward normalized by active heroes and max(N_unseen, 1).

    Returns per-unseen-tile generalized KL averaged over active rows (`sum(row_sums_b) > 0`,
    and `valid_mask_b > 0` when provided):
      (1 / max(sum_b m_b, 1)) sum_b m_b * [ sum_{i,j} (T_{b,i,j} log(T_{b,i,j} / P_{b,i,j}) - T_{b,i,j} + P_{b,i,j}) / max(N_unseen_b, 1) ]
    matching CUDA `v72_model_bwd.cu:164-205,2208-2260` bit-for-bit across self-play and League!
    """
    m = (jnp.sum(_f32(row_sums), axis=-1) > 0.0).astype(jnp.float32)
    if valid_mask is not None:
        m = m * (_f32(valid_mask) > 0.0).astype(jnp.float32)
    return _b1_cd1_fused_kl_loss_impl(logits, target_counts, row_sums, col_sums, m)


@jax.custom_vjp
def _split_belief_tokens(encoded: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Split `encoded [B, 39, W]` -> `(tiles [B, 34, W], zones [B, 4, W], red5_toks [B, 3, W])`.

    Custom VJP folds `d_red5` into `d_tiles` at `RED5_FACES` and assembles `d_encoded [B, 39, W]`
    in ONE `jnp.concatenate` — eliminating all 5 separate 61.3 MB `pad -> (B, 39, W)` ops (`306.5 MB`)!
    """
    tiles = encoded[:, 0:34, :]
    zones = encoded[:, 35:39, :]
    red5_toks = jnp.concatenate([tiles[:, i : i + 1, :] for i in RED5_FACES], axis=1)
    return tiles, zones, red5_toks


def _split_belief_tokens_fwd(encoded: jax.Array):
    return _split_belief_tokens(encoded), jnp.empty((0,), dtype=encoded.dtype)


def _split_belief_tokens_bwd(dt_carrier: jax.Array, g_outs: tuple[jax.Array, jax.Array, jax.Array]):
    d_tiles, d_zones, d_red5 = g_outs
    out_dt = dt_carrier.dtype
    B, _, W = d_tiles.shape
    f0, f1, f2 = RED5_FACES  # (4, 13, 22), strictly sorted inside 0..33
    dt_m = d_tiles.astype(out_dt)
    dz_m = d_zones.astype(out_dt)
    r0 = (_f32(d_tiles[:, f0 : f0 + 1, :]) + _f32(d_red5[:, 0:1, :])).astype(out_dt)
    r1 = (_f32(d_tiles[:, f1 : f1 + 1, :]) + _f32(d_red5[:, 1:2, :])).astype(out_dt)
    r2 = (_f32(d_tiles[:, f2 : f2 + 1, :]) + _f32(d_red5[:, 2:3, :])).astype(out_dt)
    z_hero = jnp.zeros((B, 1, W), dtype=out_dt)
    d_enc = jnp.concatenate(
        [
            dt_m[:, 0:f0, :],
            r0,
            dt_m[:, f0 + 1 : f1, :],
            r1,
            dt_m[:, f1 + 1 : f2, :],
            r2,
            dt_m[:, f2 + 1 : 34, :],
            z_hero,
            dz_m,
        ],
        axis=1,
    )
    return (d_enc,)


_split_belief_tokens.defvjp(_split_belief_tokens_fwd, _split_belief_tokens_bwd)


def belief_heads_forward(
    params: ParamsDict,
    encoded: jax.Array,
    *,
    cd1_row_sums: jax.Array | None = None,
    cd1_col_sums: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array | None, jax.Array, jax.Array]:
    """Exact Hydra3 v7.2 BeliefHeads (B1_CD1 rank-128 + B2a wait + B2b danger).

    Fuses `[w_b1_tile, w_b2_wait, w_b2_danger]` into ONE GEMM on `tiles [B, 34, W]`, uses pure
    BF16 MXU VJPs throughout (zero 6-pass `F32 x BF16` matmuls), and emits ZERO `[B, 39, W]` pads
    in backward via `_split_belief_tokens`.
    """
    W = encoded.shape[2]
    tiles, zones, red5_toks = _split_belief_tokens(encoded)

    # Fused tile-side projection: [B, 34, W] @ [134, W]^T -> [B, 34, 134] f32 (reads tiles ONCE!)
    w_tiles_all = jnp.concatenate(
        [
            _bf16(params["belief.w_b1_tile"]),
            _bf16(params["belief.w_b2_wait"]),
            _bf16(params["belief.w_b2_danger"]),
        ],
        axis=0,
    )  # [134, W] bf16
    tiles_out = _gemm_bf16_to_f32(tiles, w_tiles_all)  # [B, 34, 134] f32

    # B1_CD1 rank-128 bilinear logits (pure BF16 MXU Fwd & Bwd!)
    b1_seat_bf = _gemm_bf16(zones, params["belief.w_b1_seat"])  # [B, 4, 128] bf16
    b1_t34_bf = _bf16(tiles_out[:, :, :BELIEF_RANK])  # [B, 34, 128] bf16
    w_red5 = _bf16(params["belief.w_b1_red5"]).reshape(3, BELIEF_RANK, W)
    b1_t3_bf = _red5_proj_bf16(red5_toks, w_red5)  # [B, 3, 128] bf16
    b1_tile_bf = jnp.concatenate([b1_t34_bf, b1_t3_bf], axis=1)  # [B, 37, 128] bf16

    b1_logits = (
        _bmm_nt_bf16_to_f32(b1_seat_bf, b1_tile_bf) / math.sqrt(float(BELIEF_RANK))
        + _f32(params["belief.b1_bias"])[None, :, :]
    )  # [B, 4, 37] f32

    b1_probs = None
    if cd1_row_sums is not None and cd1_col_sums is not None:
        b1_probs = b1_sinkhorn(b1_logits, _f32(cd1_row_sums), _f32(cd1_col_sums))

    # B2a (wait) & B2b (danger) from fused tiles_out
    b2_wait = (
        jnp.swapaxes(tiles_out[:, :, BELIEF_RANK : BELIEF_RANK + 3], 1, 2)
        + _f32(params["belief.b_b2_wait"])[None, :, None]
    )  # [B, 3, 34] f32
    b2_danger = (
        jnp.swapaxes(tiles_out[:, :, BELIEF_RANK + 3 : BELIEF_RANK + 6], 1, 2)
        + _f32(params["belief.b_b2_danger"])[None, :, None]
    )  # [B, 3, 34] f32
    return b1_logits, b1_probs, b2_wait, b2_danger


def _build_belief_g_zr_21_list() -> list[list[float]]:
    """Static [21, 128] binary selector for 12 zone (35..38) + 9 red5 (4,13,22) tokens per 3-game SB."""
    rows: list[list[float]] = []
    for g in range(3):
        o = g * SEQ_LEN
        for z in range(4):
            row = [0.0] * 128
            row[o + 35 + z] = 1.0
            rows.append(row)
    for face in RED5_FACES:
        for g in range(3):
            row = [0.0] * 128
            row[g * SEQ_LEN + face] = 1.0
            rows.append(row)
    return rows


_BELIEF_G_ZR_21_LIST = _build_belief_g_zr_21_list()


@jax.custom_vjp
def _extract_belief_zr_sb(enc_sb: jax.Array) -> jax.Array:
    """Extract `[n_sb, 21, W]` BF16 (12 zones + 9 red5) from `enc_sb [n_sb, 128, W]` with BF16 MXU VJP."""
    g_21 = jnp.asarray(_BELIEF_G_ZR_21_LIST, dtype=jnp.bfloat16)
    y = lax.dot_general(
        g_21,
        _bf16(enc_sb),
        dimension_numbers=(((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    return _bf16(jnp.swapaxes(y, 0, 1))


def _extract_belief_zr_sb_fwd(enc_sb: jax.Array):
    return _extract_belief_zr_sb(enc_sb), jnp.empty((0,), dtype=enc_sb.dtype)


def _extract_belief_zr_sb_bwd(dt_carrier: jax.Array, g_zr: jax.Array):
    g_21 = jnp.asarray(_BELIEF_G_ZR_21_LIST, dtype=jnp.bfloat16)
    d_enc = lax.dot_general(
        _bf16(g_zr),
        g_21,
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    return (jnp.swapaxes(d_enc, 1, 2).astype(dt_carrier.dtype),)


_extract_belief_zr_sb.defvjp(_extract_belief_zr_sb_fwd, _extract_belief_zr_sb_bwd)


@partial(jax.custom_vjp, nondiff_argnums=(1,))
def _unpack_belief_tiles_sb(
    tiles_sb: jax.Array, orig_B: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Unpack `[n_sb, 128, 134]` projected belief tiles -> `(b1_t34_bf, b2_wait_raw, b2_danger_raw)` with 1-concat VJP."""
    n_sb = tiles_sb.shape[0]
    tiles_out = jnp.stack(
        [tiles_sb[:, 0:34, :], tiles_sb[:, 39:73, :], tiles_sb[:, 78:112, :]], axis=1
    ).reshape(n_sb * 3, 34, BELIEF_RANK + 6)[:orig_B]
    b1_t34_bf = _bf16(tiles_out[:, :, :BELIEF_RANK])
    b2_wait_raw = jnp.swapaxes(tiles_out[:, :, BELIEF_RANK : BELIEF_RANK + 3], 1, 2)
    b2_danger_raw = jnp.swapaxes(tiles_out[:, :, BELIEF_RANK + 3 : BELIEF_RANK + 6], 1, 2)
    return b1_t34_bf, b2_wait_raw, b2_danger_raw


def _unpack_belief_tiles_sb_fwd(tiles_sb: jax.Array, orig_B: int):
    outs = _unpack_belief_tiles_sb(tiles_sb, orig_B)
    return outs, (tiles_sb.shape[0], jnp.empty((0,), dtype=tiles_sb.dtype))


def _unpack_belief_tiles_sb_bwd(
    orig_B: int, res: tuple[int, jax.Array], g_outs: tuple[jax.Array, jax.Array, jax.Array]
):
    n_sb, dt_carrier = res
    d_b1_t34, d_b2w, d_b2d = g_outs
    d_tiles = jnp.concatenate(
        [_f32(d_b1_t34), jnp.swapaxes(_f32(d_b2w), 1, 2), jnp.swapaxes(_f32(d_b2d), 1, 2)],
        axis=-1,
    )
    pad_b = n_sb * 3 - orig_B
    if pad_b > 0:
        d_tiles = jnp.concatenate(
            [d_tiles, jnp.zeros((pad_b, 34, BELIEF_RANK + 6), dtype=d_tiles.dtype)], axis=0
        )
    d_3g = d_tiles.reshape(n_sb, 3, 34, BELIEF_RANK + 6)
    z5 = jnp.zeros((n_sb, 5, BELIEF_RANK + 6), dtype=jnp.float32)
    z16 = jnp.zeros((n_sb, 16, BELIEF_RANK + 6), dtype=jnp.float32)
    d_tiles_sb = jnp.concatenate(
        [d_3g[:, 0, :, :], z5, d_3g[:, 1, :, :], z5, d_3g[:, 2, :, :], z16],
        axis=1,
    )
    return (d_tiles_sb.astype(dt_carrier.dtype),)


_unpack_belief_tiles_sb.defvjp(_unpack_belief_tiles_sb_fwd, _unpack_belief_tiles_sb_bwd)


@partial(jax.custom_vjp, nondiff_argnums=(1,))
def _split_belief_zr_sb(zr_21: jax.Array, orig_B: int) -> tuple[jax.Array, jax.Array]:
    """Split `[n_sb, 21, W]` zone+red5 tokens -> `(zones [orig_B, 4, W], red5 [orig_B, 3, W])` with 1-concat VJP."""
    n_sb, _, W = zr_21.shape
    zones = zr_21[:, 0:12, :].reshape(n_sb * 3, 4, W)[:orig_B]
    red5_toks = jnp.swapaxes(zr_21[:, 12:21, :].reshape(n_sb, 3, 3, W), 1, 2).reshape(
        n_sb * 3, 3, W
    )[:orig_B]
    return zones, red5_toks


def _split_belief_zr_sb_fwd(zr_21: jax.Array, orig_B: int):
    outs = _split_belief_zr_sb(zr_21, orig_B)
    return outs, (zr_21.shape[0], zr_21.shape[2], jnp.empty((0,), dtype=zr_21.dtype))


def _split_belief_zr_sb_bwd(
    orig_B: int, res: tuple[int, int, jax.Array], g_outs: tuple[jax.Array, jax.Array]
):
    n_sb, W, dt_carrier = res
    d_zones, d_red5 = g_outs
    pad_b = n_sb * 3 - orig_B
    dz_p = (
        jnp.concatenate([d_zones, jnp.zeros((pad_b, 4, W), dtype=d_zones.dtype)], axis=0)
        if pad_b > 0
        else d_zones
    )
    dr_p = (
        jnp.concatenate([d_red5, jnp.zeros((pad_b, 3, W), dtype=d_red5.dtype)], axis=0)
        if pad_b > 0
        else d_red5
    )
    dz_12 = dz_p.reshape(n_sb, 12, W)
    dr_9 = jnp.swapaxes(dr_p.reshape(n_sb, 3, 3, W), 1, 2).reshape(n_sb, 9, W)
    return (jnp.concatenate([dz_12, dr_9], axis=1).astype(dt_carrier.dtype),)


_split_belief_zr_sb.defvjp(_split_belief_zr_sb_fwd, _split_belief_zr_sb_bwd)


def _belief_heads_proj_sb_xla(
    params: ParamsDict,
    enc_sb: jax.Array,
    orig_B: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Zero-unpack pure-JAX BeliefHeads projection directly on `enc_sb [n_sb, 128, W]`."""
    _, s_sb, W = enc_sb.shape
    assert s_sb == 128, f"Expected enc_sb [n_sb, 128, W], got {enc_sb.shape}"

    # Project all 128 tokens down from W -> 134 first, then unpack with 1-concat VJP (zero pad+add!)
    w_tiles_all = jnp.concatenate(
        [
            params["belief.w_b1_tile"],
            params["belief.w_b2_wait"],
            params["belief.w_b2_danger"],
        ],
        axis=0,
    )  # [134, W] (keeps FP32 weight gradients via _gemm_bf16_to_f32)
    tiles_sb = _gemm_bf16_to_f32(enc_sb, w_tiles_all)  # [n_sb, 128, 134] f32
    b1_t34_bf, b2_wait_raw, b2_danger_raw = _unpack_belief_tiles_sb(tiles_sb, orig_B)

    # Extract only the 12 zone + 9 red5 tokens per SB (ZERO [orig_B, 39, W] tensor!)
    zr_21 = _extract_belief_zr_sb(enc_sb)  # [n_sb, 21, W] bf16 (preserves enc_sb.dtype in BWD)
    zones, red5_toks = _split_belief_zr_sb(zr_21, orig_B)

    b1_seat_bf = _gemm_bf16(zones, params["belief.w_b1_seat"])
    w_red5 = params["belief.w_b1_red5"].reshape(3, BELIEF_RANK, W)
    b1_t3_bf = _red5_proj_bf16(red5_toks, w_red5)
    b1_tile_bf = jnp.concatenate([b1_t34_bf, b1_t3_bf], axis=1)

    b1_raw = _bmm_nt_bf16_to_f32(b1_seat_bf, b1_tile_bf) / math.sqrt(float(BELIEF_RANK))
    return b1_raw, b2_wait_raw, b2_danger_raw


def belief_heads_forward_sb(
    params: ParamsDict,
    enc_sb: jax.Array,
    orig_B: int,
    cfg: V72ModelConfig | None = None,
    *,
    cd1_row_sums: jax.Array | None = None,
    cd1_col_sums: jax.Array | None = None,
    use_pallas: bool | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array, jax.Array]:
    """Zero-unpack 3-game `enc_sb [n_sb, 128, W]` BeliefHeads (B1_CD1 rank-128 + B2a wait + B2b danger).

    Eliminates all `[orig_B, 39, W]` unpack/repack copies (`slice`/`reshape`/`pad`/`copy`) in Actor
    training. On TPU v6e (`use_pallas=True` or auto-detected TPU target), fuses all belief projections
    and bilinear B1 logits into single-HBM-read Pallas VMEM kernels (`hydra_belief_sb_fwd`/`bwd`).
    """
    del cfg
    _, s_sb, W = enc_sb.shape
    assert s_sb == 128, f"Expected enc_sb [n_sb, 128, W], got {enc_sb.shape}"
    want_pallas = (
        bool(use_pallas)
        if use_pallas is not None
        else (_is_tpu_lowering_target() or bool(interpret))
    )
    if want_pallas and (W % 128 == 0) and (BELIEF_RANK == 128):
        from ..kernels.attn_s39_packed import belief_heads_sb_proj_pallas

        b1_raw, b2_wait_raw, b2_danger_raw = belief_heads_sb_proj_pallas(
            enc_sb,
            params["belief.w_b1_tile"],
            params["belief.w_b2_wait"],
            params["belief.w_b2_danger"],
            params["belief.w_b1_seat"],
            params["belief.w_b1_red5"],
            orig_B,
            interpret=interpret,
        )
    else:
        b1_raw, b2_wait_raw, b2_danger_raw = _belief_heads_proj_sb_xla(params, enc_sb, orig_B)

    b1_logits = b1_raw + _f32(params["belief.b1_bias"])[None, :, :]
    b1_probs = None
    if cd1_row_sums is not None and cd1_col_sums is not None:
        b1_probs = b1_sinkhorn(b1_logits, _f32(cd1_row_sums), _f32(cd1_col_sums))

    b2_wait = b2_wait_raw + _f32(params["belief.b_b2_wait"])[None, :, None]
    b2_danger = b2_danger_raw + _f32(params["belief.b_b2_danger"])[None, :, None]
    return b1_logits, b1_probs, b2_wait, b2_danger
