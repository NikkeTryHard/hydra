from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels.arch.v6e.edit_scorer.common import (
    _K_MAX,
    _fast_sigmoid_tanh,
)
from hydra3_tpu.kernels.arch.v6e.edit_scorer.sol_1ch_common import (
    _G_SUB_SB,
    _sum8,
)
from hydra3_tpu.kernels.arch.v6e.edit_scorer.sol_1ch_v73_common import _sum_sublanes_8


def _pack_chosen_idx_sb(
    chosen_idx: jax.Array,  # [orig_b] i32
    valid_bk: jax.Array,  # [orig_b, 32] bool
    n_tiles: int,
    *,
    n_sub: int,
) -> jax.Array:
    """Sanitize `chosen_idx` against `valid_bk` and broadcast to `[n_tiles, bg, 128]` i32."""
    orig_b = valid_bk.shape[0]
    bg = n_sub * _G_SUB_SB
    b_pad = n_tiles * bg
    ch_i32 = chosen_idx.astype(jnp.int32)
    assert ch_i32.shape == (orig_b,), f"Expected 1D chosen_idx ({orig_b},), got {ch_i32.shape}"
    ch_in_rng = (ch_i32 >= 0) & (ch_i32 < _K_MAX)
    ch_clip = jnp.clip(ch_i32, 0, _K_MAX - 1)
    ch_ok = ch_in_rng & valid_bk[jnp.arange(orig_b, dtype=jnp.int32), ch_clip]
    ch_clean = jnp.where(ch_ok, ch_clip, jnp.int32(-1))
    if b_pad > orig_b:
        ch_clean = jnp.pad(ch_clean, (0, b_pad - orig_b), constant_values=jnp.int32(-1))
    return jnp.broadcast_to(ch_clean.reshape(n_tiles, bg, 1), (n_tiles, bg, 128))


def _unpack_chosen_mid_sb(
    chosen_mid_tiles: jax.Array,  # [n_tiles, bg, W] bf16
    orig_b: int,
) -> jax.Array:
    """Unpack tiled chosen-action mid activations `[n_tiles, bg, W]` -> `[orig_b, W]` bf16."""
    n_tiles, bg, W = chosen_mid_tiles.shape
    return chosen_mid_tiles.reshape(n_tiles * bg, W)[:orig_b, :]


def _pack_d_chosen_mid_sb(
    d_chosen_mid: jax.Array,  # [orig_b, W] bf16/f32
    n_tiles: int,
    *,
    n_sub: int,
) -> jax.Array:
    """Pad `[orig_b, W]` cotangent for `chosen_mid_act` into `[n_tiles, bg, W]` bf16."""
    orig_b, W = d_chosen_mid.shape
    bg = n_sub * _G_SUB_SB
    b_pad = n_tiles * bg
    dm = d_chosen_mid if d_chosen_mid.dtype == jnp.bfloat16 else d_chosen_mid.astype(jnp.bfloat16)
    if b_pad > orig_b:
        dm = jnp.pad(dm, ((0, b_pad - orig_b), (0, 0)), constant_values=jnp.bfloat16(0.0))
    return dm.reshape(n_tiles, bg, W)


def _make_chosen_sel_8x128(
    ch_idx_ref,  # VMEM [bg, 128] i32
    *,
    g0: int,
    half_off: int,
) -> jax.Array:
    """Build `(8, 128)` bf16 one-hot selector mapping 8 games x 16 candidates in `[half_off, +16)`."""
    r8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    c128 = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
    g_lane = c128 >> 4
    k_lane = (c128 & 15) + jnp.int32(half_off)
    ch_8 = ch_idx_ref[g0 : g0 + 8, :]
    hit = (r8 == g_lane) & (ch_8 == k_lane)
    return jnp.where(hit, jnp.bfloat16(1.0), jnp.bfloat16(0.0))


def _run_l2_and_l1_bwd_half_v73(
    h1_t_ref,
    aux_ref,
    rstd_8_ref,
    ah_col_buf,
    dy_8xnc_ref,
    mid_t_buf,
    dv_t_buf,
    dh1_t_buf,
    da_buf,
    wmid_ref,
    bmid_t_ref,
    wout_t_ref,
    dwmid_acc,
    dbmid_t_acc,
    dwout_t_acc,
    *,
    n_cand_half: int,
    W: int,
    pre_rmsnorm: bool,
    fp32_head: bool,
    ch_idx_ref=None,
    d_ch_ref=None,
    half_off: int = 0,
) -> None:
    """Layer-2 FWD+BWD (+ optional fused `d_chosen_mid`) & lane-local Pre-RMSNorm L1 BWD -> `da_buf`."""
    dot_kw = {"preferred_element_type": jnp.float32}
    has_ch = (ch_idx_ref is not None) and (d_ch_ref is not None)
    h1_t_v = h1_t_ref[...]
    mid_t_buf[...] = lax.dot_general(
        wmid_ref[...], h1_t_v, (((1,), (0,)), ((), ())), **dot_kw
    ).astype(jnp.bfloat16)

    for c0 in range(0, n_cand_half, 128):
        dy_8 = dy_8xnc_ref[:, c0 : c0 + 128]
        dy_64 = jnp.concatenate([dy_8] * 8, axis=0)
        g0 = c0 >> 4
        sel_8x128 = _make_chosen_sel_8x128(ch_idx_ref, g0=g0, half_off=half_off) if has_ch else None
        for w128 in range(0, W, 128):
            d_ch_128 = (
                lax.dot_general(
                    d_ch_ref[g0 : g0 + 8, w128 : w128 + 128],
                    sel_8x128,
                    (((0,), (0,)), ((), ())),
                    **dot_kw,
                )
                if has_ch
                else None
            )
            for sub_w in (0, 64):
                w0 = w128 + sub_w
                v64 = (
                    mid_t_buf[w0 : w0 + 64, c0 : c0 + 128].astype(jnp.float32)
                    + h1_t_ref[w0 : w0 + 64, c0 : c0 + 128].astype(jnp.float32)
                    + bmid_t_ref[w0 : w0 + 64, :]
                )
                sig = _fast_sigmoid_tanh(v64)
                h2_f = v64 * sig
                dsilu_v = sig * (1.0 + v64 * (1.0 - sig))
                if not fp32_head:
                    h2_f = h2_f.astype(jnp.bfloat16).astype(jnp.float32)
                    dsilu_v = dsilu_v.astype(jnp.bfloat16).astype(jnp.float32)
                dwout_t_acc[w0 : w0 + 64, :] = dwout_t_acc[w0 : w0 + 64, :] + h2_f * dy_64
                dh2_64 = dy_64 * wout_t_ref[w0 : w0 + 64, :]
                if d_ch_128 is not None:
                    dh2_64 = dh2_64 + d_ch_128[sub_w : sub_w + 64, :]
                dv_64 = dh2_64 * dsilu_v
                dbmid_t_acc[w0 : w0 + 64, :] = dbmid_t_acc[w0 : w0 + 64, :] + dv_64
                dv_t_buf[w0 : w0 + 64, c0 : c0 + 128] = dv_64.astype(jnp.bfloat16)

    dwmid_acc[...] = dwmid_acc[...] + lax.dot_general(
        dv_t_buf[...], h1_t_v, (((1,), (1,)), ((), ())), **dot_kw
    )
    dh1_t_buf[...] = lax.dot_general(
        wmid_ref[...], dv_t_buf[...], (((0,), (0,)), ((), ())), **dot_kw
    )

    if pre_rmsnorm:
        inv_w = jnp.float32(1.0 / float(W))
        for c0 in range(0, n_cand_half, 128):
            for w0 in range(0, W, 128):
                ah_col_buf[w0 : w0 + 128, :] = jnp.swapaxes(
                    aux_ref[c0 : c0 + 128, w0 : w0 + 128], 0, 1
                )
            dot_8 = jnp.zeros((8, 128), dtype=jnp.float32)
            for w0 in range(0, W, 64):
                dh1_64 = dh1_t_buf[w0 : w0 + 64, c0 : c0 + 128] + dv_t_buf[
                    w0 : w0 + 64, c0 : c0 + 128
                ].astype(jnp.float32)
                ah_64 = ah_col_buf[w0 : w0 + 64, :].astype(jnp.float32)
                sig_ah = _fast_sigmoid_tanh(ah_64)
                dah_64 = dh1_64 * (sig_ah * (1.0 + ah_64 * (1.0 - sig_ah)))
                dh1_t_buf[w0 : w0 + 64, c0 : c0 + 128] = dah_64
                dot_8 = dot_8 + _sum8(dah_64 * ah_64)
            cbar_8 = _sum_sublanes_8(dot_8) * inv_w
            cbar_64 = jnp.concatenate([cbar_8] * 8, axis=0)
            rstd_8 = rstd_8_ref[:, c0 : c0 + 128]
            rstd_64 = jnp.concatenate([rstd_8] * 8, axis=0)
            for w0 in range(0, W, 64):
                dah_64 = dh1_t_buf[w0 : w0 + 64, c0 : c0 + 128]
                ah_64 = ah_col_buf[w0 : w0 + 64, :].astype(jnp.float32)
                da_64 = rstd_64 * (dah_64 - ah_64 * cbar_64)
                dv_t_buf[w0 : w0 + 64, c0 : c0 + 128] = da_64.astype(jnp.bfloat16)
            for w0 in range(0, W, 128):
                da_buf[c0 : c0 + 128, w0 : w0 + 128] = jnp.swapaxes(
                    dv_t_buf[w0 : w0 + 128, c0 : c0 + 128], 0, 1
                )
    else:
        for r0 in range(0, n_cand_half, 128):
            for c0 in range(0, W, 128):
                dh1_128 = dh1_t_buf[c0 : c0 + 128, r0 : r0 + 128] + dv_t_buf[
                    c0 : c0 + 128, r0 : r0 + 128
                ].astype(jnp.float32)
                dh1_t_128 = jnp.swapaxes(dh1_128, 0, 1)
                da_buf[r0 : r0 + 128, c0 : c0 + 128] = (
                    dh1_t_128 * aux_ref[r0 : r0 + 128, c0 : c0 + 128].astype(jnp.float32)
                ).astype(jnp.bfloat16)
