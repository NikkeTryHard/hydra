"""Shared one-hot plans, VMEM GEMM/norm helpers, and weight vector packing."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from hydra3_tpu.ext.arch.v6e.epsilon_vmem.common import (
    EPS_FIXED,
    EPS_HIDDEN,
    _align_up,
    _vperm_axis1,
)

_V_EMB_G = (0, 1, 2, 3, 4, 5, 6, 14, 15, 16, 19)
_V_OFF_G = (0, 5, 10, 23, 40, 57, 76, 95, 99, 104, 143)
_V_FLG_G = (7, 8, 9, 10, 11, 12, 13, 17, 18, 20)

_V_EMB_P = (0, 1, 2, 3, 7, 8, 9, 10, 11, 14, 16, 17, 18, 19, 20)
_V_OFF_P = (0, 5, 10, 15, 25, 30, 35, 122, 128, 137, 163, 178, 193, 208, 223)
_V_FLG_P = (4, 5, 6, 12, 13, 15)

_V_EMB_T = (0, 1, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15)
_V_OFF_T = (0, 35, 44, 49, 54, 63, 67, 71, 75, 78, 81, 84)
_V_FLG_T = (2, 3, 7, 8, 16, 17)

_V_EMB_E = (0, 1, 2, 6, 7, 8, 9, 10)
_V_OFF_E = (0, 8, 13, 54, 59, 94, 99, 104)
_V_FLG_E = (3, 4, 5, 11)

_V_EMB_C = (0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17)
_V_OFF_C = (0, 12, 47, 53, 92, 100, 110, 118, 133, 168, 182, 186, 210, 224, 236, 249)
_V_FLG_C = (4, 5)


def _build_onehot_plan(
    emb_cols: tuple[int, ...],
    offs: tuple[int, ...],
    tab_rows: int,
) -> tuple[
    tuple[tuple[int, int, int], ...],
    tuple[tuple[int, tuple[tuple[int, int, int], ...]], ...],
    int,
    np.ndarray,
]:
    """Build compile-time zero-XLU 8-row stripe one-hot plan (+ bias row at `tab_rows`).

    Returns `(fields, stripes, cat_pad, field_oh)` where:
      - `fields`: tuple of `(col_i, off_i, width_i)` per categorical field
      - `stripes`: tuple of `(r0, segments)` for each 8-row stripe in `0..cat_pad`;
        each segment is `(j_start, j_end, owner)` with `owner >= 0` (field idx), `-1` (bias row),
        or `-2` (zero pad row)
      - `cat_pad`: `align_up(tab_rows + 1, 8)` (always leaves room for bias row `tab_rows`).
    """
    widths = [(offs[i + 1] if i + 1 < len(offs) else tab_rows) - offs[i] for i in range(len(offs))]
    field_oh = np.zeros((tab_rows, len(emb_cols)), dtype=np.float32)
    fields: list[tuple[int, int, int]] = []
    row_owner: list[int] = [-2] * _align_up(tab_rows + 1, 8)
    for f_i, (col, off, w) in enumerate(zip(emb_cols, offs, widths, strict=True)):
        field_oh[off : off + w, f_i] = 1.0
        fields.append((col, off, w))
        for r in range(off, off + w):
            row_owner[r] = f_i
    row_owner[tab_rows] = -1  # constant 1.0 bias row
    cat_pad = len(row_owner)
    stripes: list[tuple[int, tuple[tuple[int, int, int], ...]]] = []
    for r0 in range(0, cat_pad, 8):
        segs: list[tuple[int, int, int]] = []
        j = 0
        while j < 8:
            own = row_owner[r0 + j]
            j_end = j + 1
            while j_end < 8 and row_owner[r0 + j_end] == own:
                j_end += 1
            segs.append((j, j_end, own))
            j = j_end
        stripes.append((r0, tuple(segs)))
    return tuple(fields), tuple(stripes), cat_pad, field_oh


_OH_FLDS_G, _OH_STR_G, _CAT_PAD_G, _FOH_G = _build_onehot_plan(_V_EMB_G, _V_OFF_G, 149)
_OH_FLDS_P, _OH_STR_P, _CAT_PAD_P, _FOH_P = _build_onehot_plan(_V_EMB_P, _V_OFF_P, 238)
_OH_FLDS_T, _OH_STR_T, _CAT_PAD_T, _FOH_T = _build_onehot_plan(_V_EMB_T, _V_OFF_T, 91)
_OH_FLDS_E, _OH_STR_E, _CAT_PAD_E, _FOH_E = _build_onehot_plan(_V_EMB_E, _V_OFF_E, 193)
_OH_FLDS_C, _OH_STR_C, _CAT_PAD_C, _FOH_C = _build_onehot_plan(_V_EMB_C, _V_OFF_C, 255)


def _precontract_embed_matrix_t(
    tab: jax.Array,
    proj_w: jax.Array,
    proj_b: jax.Array,
    field_oh: np.ndarray,
    cat_pad: int,
    cont_pad: int,
) -> jax.Array:
    """Pre-contract `[W_emb; bias; pad; W_cont; pad]` in exact FP32 as `[cat_pad + cont_pad, 256]`.

    Keeping the minor dim at `256` (`2 * 128`) satisfies TPU VMEM alignment for every K without
    wasting padding, and `lax.dot_general(..., (((0,), (0,)), ((), ())))` fuses LHS transpose on MXU.
    """
    n_rows, emb_dim = int(tab.shape[0]), int(tab.shape[1])
    n_emb = int(field_oh.shape[1])
    cat_in = n_emb * emb_dim
    tab_exp = (jnp.asarray(field_oh)[:, :, None] * tab.astype(jnp.float32)[:, None, :]).reshape(
        n_rows, cat_in
    )
    w_emb = jnp.matmul(
        tab_exp, proj_w[:cat_in].astype(jnp.float32), precision=lax.Precision.HIGHEST
    )  # [n_rows, 256]
    b_row = proj_b.astype(jnp.float32)[None, :]  # [1, 256]
    cat_parts = [w_emb, b_row]
    if cat_pad > n_rows + 1:
        cat_parts.append(jnp.zeros((cat_pad - n_rows - 1, EPS_HIDDEN), dtype=jnp.float32))
    w_cont_raw = proj_w[cat_in:].astype(jnp.float32)  # [n_cont, 256]
    n_cont = int(w_cont_raw.shape[0])
    cont_parts = [w_cont_raw]
    if cont_pad > n_cont:
        cont_parts.append(jnp.zeros((cont_pad - n_cont, EPS_HIDDEN), dtype=jnp.float32))
    return jnp.concatenate([*cat_parts, *cont_parts], axis=0)


def _gemm_lhs_t_pallas(
    lhs_t: jax.Array,
    rhs: jax.Array,
    *,
    use_bf16: bool,
    prec: lax.Precision,
) -> jax.Array:
    """Exact precision-preserving VMEM matmul (`lhs_t.T @ rhs`, FP32 accumulator)."""
    if use_bf16:
        return lax.dot_general(
            lhs_t.astype(jnp.bfloat16),
            rhs.astype(jnp.bfloat16),
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
    return lax.dot_general(
        lhs_t,
        rhs,
        (((0,), (0,)), ((), ())),
        precision=prec,
        preferred_element_type=jnp.float32,
    )


def _sum8_32(v32: jax.Array) -> jax.Array:
    """Pure-VPU balanced 2-deep pairwise sum `(32, 128) -> (8, 128)` with zero XLU."""
    return (v32[0:8] + v32[8:16]) + (v32[16:24] + v32[24:32])


def _silu_f32(x: jax.Array, *, use_exact: bool = False) -> jax.Array:
    """Single-EUP-op TPU v6e `vtanh` SiLU (`<= 1e-7` err), or exact `jax.nn.silu` in FP32 mode."""
    if use_exact:
        return jax.nn.silu(x)
    return x * (jnp.float32(0.5) * jnp.tanh(jnp.float32(0.5) * x) + jnp.float32(0.5))


def _gemm_pallas(
    lhs: jax.Array,
    rhs: jax.Array,
    *,
    use_bf16: bool,
    prec: lax.Precision,
) -> jax.Array:
    """Exact precision-preserving VMEM matmul (`lhs @ rhs`, FP32 accumulator)."""
    if use_bf16:
        return lax.dot_general(
            lhs.astype(jnp.bfloat16),
            rhs.astype(jnp.bfloat16),
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
    return lax.dot_general(
        lhs,
        rhs,
        (((1,), (0,)), ((), ())),
        precision=prec,
        preferred_element_type=jnp.float32,
    )


def _rmsnorm_256_vmem(
    src_ref: Any,
    dst_ref: Any,
    vec_ref: Any,
    gain_off: int,
    n_cols: int,
) -> None:
    """Zero-XLU 32-row VREG-safe exact FP32 `RMSNorm` along `axis=0` on `[256, n_cols]`."""
    inv_256 = jnp.float32(1.0 / 256.0)
    eps = jnp.float32(1.0e-5)
    for c0 in range(0, n_cols, 128):
        c1 = c0 + 128
        acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
        for r0 in range(0, 256, 32):
            v = src_ref[r0 : r0 + 32, c0:c1]
            acc8 = acc8 + _sum8_32(v * v)
        rstd = lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_256 + eps)
        for r0 in range(0, 256, 32):
            dst_ref[r0 : r0 + 32, c0:c1] = (
                src_ref[r0 : r0 + 32, c0:c1] * rstd * vec_ref[gain_off + r0 : gain_off + r0 + 32, :]
            )


def _add_bias_2d_vmem(
    buf_ref: Any,
    vec_ref: Any,
    bias_off: int,
    n_rows: int,
    n_cols: int,
) -> None:
    """In-place 32-row VREG-safe bias add on `[n_rows, n_cols]` from pre-broadcast `vec_ref`."""
    for c0 in range(0, n_cols, 128):
        c1 = c0 + 128
        for r0 in range(0, n_rows, 32):
            buf_ref[r0 : r0 + 32, c0:c1] = (
                buf_ref[r0 : r0 + 32, c0:c1] + vec_ref[bias_off + r0 : bias_off + r0 + 32, :]
            )


def _res_add_bias_rmsnorm_256_vmem(
    h_ref: Any,
    delta_ref: Any,
    vec_ref: Any,
    bias_off: int,
    gain_off: int,
    dst_norm_ref: Any,
    n_cols: int,
) -> None:
    """Fused `h += delta + bias` + zero-XLU `RMSNorm(h, gain) -> dst_norm` in 32-row stripes."""
    inv_256 = jnp.float32(1.0 / 256.0)
    eps = jnp.float32(1.0e-5)
    for c0 in range(0, n_cols, 128):
        c1 = c0 + 128
        acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
        for r0 in range(0, 256, 32):
            hv = (
                h_ref[r0 : r0 + 32, c0:c1]
                + delta_ref[r0 : r0 + 32, c0:c1]
                + vec_ref[bias_off + r0 : bias_off + r0 + 32, :]
            )
            h_ref[r0 : r0 + 32, c0:c1] = hv
            acc8 = acc8 + _sum8_32(hv * hv)
        rstd = lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_256 + eps)
        for r0 in range(0, 256, 32):
            dst_norm_ref[r0 : r0 + 32, c0:c1] = (
                h_ref[r0 : r0 + 32, c0:c1] * rstd * vec_ref[gain_off + r0 : gain_off + r0 + 32, :]
            )


def _silu_bias_512_vmem(
    mid_ref: Any,
    vec_ref: Any,
    bias_off: int,
    n_cols: int,
    *,
    use_exact: bool = False,
) -> None:
    """In-place 32-row VREG-safe `SiLU(mid + bias)` on `[512, n_cols]`."""
    for c0 in range(0, n_cols, 128):
        c1 = c0 + 128
        for r0 in range(0, 512, 32):
            mid_ref[r0 : r0 + 32, c0:c1] = _silu_f32(
                mid_ref[r0 : r0 + 32, c0:c1] + vec_ref[bias_off + r0 : bias_off + r0 + 32, :],
                use_exact=use_exact,
            )


def _res_add_bias_256_vmem(
    h_ref: Any,
    delta_ref: Any,
    vec_ref: Any,
    bias_off: int,
    n_cols: int,
) -> None:
    """In-place 32-row VREG-safe `h += delta + bias` on `[256, n_cols]`."""
    for c0 in range(0, n_cols, 128):
        c1 = c0 + 128
        for r0 in range(0, 256, 32):
            h_ref[r0 : r0 + 32, c0:c1] = (
                h_ref[r0 : r0 + 32, c0:c1]
                + delta_ref[r0 : r0 + 32, c0:c1]
                + vec_ref[bias_off + r0 : bias_off + r0 + 32, :]
            )


def _ffn_out_epilogue_dual(
    o_a: Any,
    h_a: Any,
    x_a: Any,
    mid_a: Any,
    o_b: Any,
    h_b: Any,
    x_b: Any,
    mid_b: Any,
    w_out_ref: Any,
    w_up_ref: Any,
    w_down_ref: Any,
    vec_ref: Any,
    *,
    off_out_b: int,
    off_ffn_norm: int,
    off_up_b: int,
    off_down_b: int,
    n_cols: int,
    use_bf16: bool,
    gemm_prec: lax.Precision,
) -> None:
    """Dual-MXU A/B ping-pong `Out + Res + RMSNorm + Up + SiLU + Down + Res` on `[256, n_cols]`."""
    x_a[...] = _gemm_pallas(w_out_ref[...], o_a[...], use_bf16=use_bf16, prec=gemm_prec)
    x_b[...] = _gemm_pallas(w_out_ref[...], o_b[...], use_bf16=use_bf16, prec=gemm_prec)

    _res_add_bias_rmsnorm_256_vmem(h_a, x_a, vec_ref, off_out_b, off_ffn_norm, x_a, n_cols)
    mid_a[...] = _gemm_pallas(w_up_ref[...], x_a[...], use_bf16=use_bf16, prec=gemm_prec)
    _res_add_bias_rmsnorm_256_vmem(h_b, x_b, vec_ref, off_out_b, off_ffn_norm, x_b, n_cols)
    mid_b[...] = _gemm_pallas(w_up_ref[...], x_b[...], use_bf16=use_bf16, prec=gemm_prec)

    use_exact = (not use_bf16) and (gemm_prec == lax.Precision.HIGHEST)
    _silu_bias_512_vmem(mid_a, vec_ref, off_up_b, n_cols, use_exact=use_exact)
    x_a[...] = _gemm_pallas(w_down_ref[...], mid_a[...], use_bf16=use_bf16, prec=gemm_prec)
    _silu_bias_512_vmem(mid_b, vec_ref, off_up_b, n_cols, use_exact=use_exact)
    x_b[...] = _gemm_pallas(w_down_ref[...], mid_b[...], use_bf16=use_bf16, prec=gemm_prec)

    _res_add_bias_256_vmem(h_a, x_a, vec_ref, off_down_b, n_cols)
    _res_add_bias_256_vmem(h_b, x_b, vec_ref, off_down_b, n_cols)


def _ffn_out_epilogue_single(
    o_a: Any,
    h_a: Any,
    x_a: Any,
    mid_a: Any,
    w_out_ref: Any,
    w_up_ref: Any,
    w_down_ref: Any,
    vec_ref: Any,
    *,
    off_out_b: int,
    off_ffn_norm: int,
    off_up_b: int,
    off_down_b: int,
    n_cols: int,
    use_bf16: bool,
    gemm_prec: lax.Precision,
) -> None:
    """Single-cohort `Out + Res + RMSNorm + Up + SiLU + Down + Res` fallback (when `eff_st == 1`)."""
    x_a[...] = _gemm_pallas(w_out_ref[...], o_a[...], use_bf16=use_bf16, prec=gemm_prec)
    _res_add_bias_rmsnorm_256_vmem(h_a, x_a, vec_ref, off_out_b, off_ffn_norm, x_a, n_cols)
    mid_a[...] = _gemm_pallas(w_up_ref[...], x_a[...], use_bf16=use_bf16, prec=gemm_prec)
    use_exact = (not use_bf16) and (gemm_prec == lax.Precision.HIGHEST)
    _silu_bias_512_vmem(mid_a, vec_ref, off_up_b, n_cols, use_exact=use_exact)
    x_a[...] = _gemm_pallas(w_down_ref[...], mid_a[...], use_bf16=use_bf16, prec=gemm_prec)
    _res_add_bias_256_vmem(h_a, x_a, vec_ref, off_down_b, n_cols)


def _fill_onehot_128(
    cat_2d: jax.Array,
    fields: tuple[tuple[int, int, int], ...],
    stripes: tuple[tuple[int, tuple[tuple[int, int, int], ...]], ...],
    tab_rows: int,
    x_dst: Any,
    c0: int,
) -> None:
    """Fill `x_dst[0:cat_pad, c0:c0+128]` with exact 0/1 one-hot indicators + bias row (0 XLU).

    Uses pure `(8, 128)` `int32` compares (zero `bool` broadcasts, zero `tpu.dynamic_gather`).
    """
    c1 = c0 + 128
    sub8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    one_8 = jnp.ones((8, 128), dtype=jnp.float32)
    zero_8 = jnp.zeros((8, 128), dtype=jnp.float32)
    bias_8 = jnp.full((8, 128), tab_rows, dtype=jnp.int32)
    pad_8 = jnp.full((8, 128), -1, dtype=jnp.int32)

    idx_f = [
        jnp.clip(cat_2d[col_i : col_i + 1, :], jnp.int32(0), jnp.int32(w_i - 1)) + jnp.int32(off_i)
        for col_i, off_i, w_i in fields
    ]

    def _seg_target(own: int) -> jax.Array:
        if own >= 0:
            return jnp.broadcast_to(idx_f[own], (8, 128))
        if own == -1:
            return bias_8
        return pad_8

    def _build_target(segs: tuple[tuple[int, int, int], ...]) -> jax.Array:
        if len(segs) == 1:
            return _seg_target(segs[0][2])
        mid = len(segs) // 2
        split_j = segs[mid][0]
        return jnp.where(
            sub8 < jnp.int32(split_j), _build_target(segs[:mid]), _build_target(segs[mid:])
        )

    for r0, segs in stripes:
        target = _build_target(segs)
        x_dst[r0 : r0 + 8, c0:c1] = jnp.where((sub8 + jnp.int32(r0)) == target, one_8, zero_8)


def _pack_enc_vec_t(
    attn_norm: jax.Array,
    qkv_b: jax.Array,
    out_b: jax.Array,
    ffn_norm: jax.Array,
    up_b: jax.Array,
    down_b: jax.Array,
    final_gain: jax.Array | None = None,
    cand_kv_b: jax.Array | None = None,
) -> jax.Array:
    """Pack pre-broadcast `[rows, 128]` FP32 norms & biases with exact 0.25 Q-bias bake."""
    qkv_b_s = jnp.concatenate(
        [qkv_b[:128].astype(jnp.float32) * jnp.float32(0.25), qkv_b[128:].astype(jnp.float32)],
        axis=0,
    )
    parts = [
        attn_norm.astype(jnp.float32),
        qkv_b_s,
        out_b.astype(jnp.float32),
        ffn_norm.astype(jnp.float32),
        up_b.astype(jnp.float32),
        down_b.astype(jnp.float32),
    ]
    if final_gain is not None:
        parts.append(final_gain.astype(jnp.float32))
    if cand_kv_b is not None:
        parts.append(cand_kv_b.astype(jnp.float32))
    v1d = jnp.concatenate(parts, axis=0)
    return jnp.broadcast_to(v1d[:, None], (int(v1d.shape[0]), 128))


# Row offsets inside `_pack_enc_vec_t`
_EOFF_ATTN_NORM = 0
_EOFF_Q_B = 256
_EOFF_KV_B = 384
_EOFF_OUT_B = 640
_EOFF_FFN_NORM = 896
_EOFF_UP_B = 1152
_EOFF_DOWN_B = 1664
_EOFF_FINAL_GAIN = 1920
_EOFF_CAND_KV_B = 2176


def _pack_pair_64_vmem(
    src_a_256x128: Any,
    src_b_256x128: Any,
    dst_ref: Any,
    dst_c0: int,
    *,
    src_a_c0: int = 0,
    src_b_c0: int = 0,
) -> None:
    """Pack cols `0..63` of two `[256, 128]` tiles into `[256, dst_c0:dst_c0+128]` via `vperm`."""
    col32 = lax.broadcasted_iota(jnp.int32, (32, 128), 1)
    sh32 = jnp.maximum(col32 - jnp.int32(64), jnp.int32(0))
    for r0 in range(0, 256, 32):
        r1 = r0 + 32
        va = src_a_256x128[r0:r1, src_a_c0 : src_a_c0 + 128]
        vb = _vperm_axis1(src_b_256x128[r0:r1, src_b_c0 : src_b_c0 + 128], sh32)
        dst_ref[r0:r1, dst_c0 : dst_c0 + 128] = jnp.where(col32 < jnp.int32(64), va, vb)


def _extract_8g_st0(
    x_a: Any,
    x_b: Any,
    tmp_st0: Any,
    st0_out_ref: Any,
) -> None:
    """Extract col `{0, 64, 128, 192}` from `x_a` and `x_b` `[256, 256]` into `st0_out [8, 256]`."""
    col32 = lax.broadcasted_iota(jnp.int32, (32, 128), 1)
    i_01 = jnp.where(col32 == jnp.int32(1), jnp.int32(64), jnp.int32(0))
    i_23 = jnp.where(col32 == jnp.int32(3), jnp.int32(64), jnp.int32(0))
    i_45 = jnp.where(col32 == jnp.int32(5), jnp.int32(64), jnp.int32(0))
    i_67 = jnp.where(col32 == jnp.int32(7), jnp.int32(64), jnp.int32(0))
    for r0 in range(0, 256, 32):
        r1 = r0 + 32
        v01 = _vperm_axis1(x_a[r0:r1, 0:128], i_01)
        v23 = _vperm_axis1(x_a[r0:r1, 128:256], i_23)
        v45 = _vperm_axis1(x_b[r0:r1, 0:128], i_45)
        v67 = _vperm_axis1(x_b[r0:r1, 128:256], i_67)
        v03 = jnp.where(col32 < jnp.int32(2), v01, v23)
        v47 = jnp.where(col32 < jnp.int32(6), v45, v67)
        tmp_st0[r0:r1, :] = jnp.where(col32 < jnp.int32(4), v03, v47)
    st0_out_ref[0:8, 0:128] = jnp.swapaxes(tmp_st0[0:128, :], 0, 1)[0:8, :]
    st0_out_ref[0:8, 128:256] = jnp.swapaxes(tmp_st0[128:256, :], 0, 1)[0:8, :]


def _store_masked_kv_4g(
    src_buf: Any,
    vec_ref: Any,
    bias_off: int,
    dst_ref: Any,
    dst_idx: Any,
) -> None:
    """Add `cand_kv_b` and zero `local_col >= 39` while storing `[256, 256]` -> `kv_4g`."""
    col32 = lax.broadcasted_iota(jnp.int32, (32, 128), 1)
    loc32 = jnp.where(col32 < jnp.int32(64), col32, col32 - jnp.int32(64))
    m_fix = loc32 < jnp.int32(EPS_FIXED)
    for c0 in (0, 128):
        c1 = c0 + 128
        for r0 in range(0, 256, 32):
            r1 = r0 + 32
            v = src_buf[r0:r1, c0:c1] + vec_ref[bias_off + r0 : bias_off + r1, :]
            dst_ref[dst_idx, r0:r1, c0:c1] = jnp.where(m_fix, v, jnp.float32(0.0))


def _store_masked_tile_proj_4g(
    src_buf: Any,
    dst_ref: Any,
    dst_idx: Any,
) -> None:
    """Zero outside `5 <= local_col < 39` while storing `[256, 256]` -> `tile_proj_4g`."""
    col32 = lax.broadcasted_iota(jnp.int32, (32, 128), 1)
    loc32 = jnp.where(col32 < jnp.int32(64), col32, col32 - jnp.int32(64))
    m_tile = (loc32 >= jnp.int32(5)) & (loc32 < jnp.int32(EPS_FIXED))
    for c0 in (0, 128):
        c1 = c0 + 128
        for r0 in range(0, 256, 32):
            r1 = r0 + 32
            dst_ref[dst_idx, r0:r1, c0:c1] = jnp.where(
                m_tile, src_buf[r0:r1, c0:c1], jnp.float32(0.0)
            )


_COFF_PROJ_B = 0
_COFF_QNORM = 256
_COFF_Q_B = 512
_COFF_OUT_B = 640
_COFF_FFN_NORM = 896
_COFF_UP_B = 1152
_COFF_DOWN_B = 1664
_COFF_DV_NORM = 1920
_COFF_DV_HID_B = 2176
_COFF_DV_OUT = 2432


def _pack_cand_vec_t(
    cand_proj_b: jax.Array,
    cand_qnorm: jax.Array,
    cand_q_b: jax.Array,
    cand_out_b: jax.Array,
    cand_ffn_norm: jax.Array,
    cand_up_b: jax.Array,
    cand_down_b: jax.Array,
    dv_norm: jax.Array,
    dv_hid_b: jax.Array,
    dv_out: jax.Array,
) -> jax.Array:
    """Pack pre-broadcast `[2688, 128]` FP32 norms/biases/dv_out (with 0.25 Q-bias bake)."""
    v1d = jnp.concatenate(
        [
            cand_proj_b.astype(jnp.float32),
            cand_qnorm.astype(jnp.float32),
            cand_q_b.astype(jnp.float32) * jnp.float32(0.25),
            cand_out_b.astype(jnp.float32),
            cand_ffn_norm.astype(jnp.float32),
            cand_up_b.astype(jnp.float32),
            cand_down_b.astype(jnp.float32),
            dv_norm.astype(jnp.float32),
            dv_hid_b.astype(jnp.float32),
            dv_out.astype(jnp.float32),
        ],
        axis=0,
    )
    return jnp.broadcast_to(v1d[:, None], (int(v1d.shape[0]), 128))
