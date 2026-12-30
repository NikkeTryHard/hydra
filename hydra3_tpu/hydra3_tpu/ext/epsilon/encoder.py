"""Encoder helpers and XLA fallback encoder stages for Epsilon-Prism v760."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..epsilon_vmem import eps_rel_self_attn_pallas, rel_attr_to_rel_codes
from .weights import (
    _EMB_FIELD_OH_E,
    _EMB_FIELD_OH_G,
    _EMB_FIELD_OH_P,
    _EMB_FIELD_OH_T,
    _EMB_SPEC_E,
    _EMB_SPEC_G,
    _EMB_SPEC_P,
    _EMB_SPEC_T,
    _FLG_E_SLICES,
    _FLG_G_SLICES,
    _FLG_P_SLICES,
    _FLG_T_SLICES,
    _REL_CHUNK_MAX_ELEMS,
    _REL_NIBBLE_SHIFTS,
    _REL_NIBBLE_TARGETS,
    _REL_VOCAB,
    EPS_ATTN_DIM,
    EPS_FIXED,
    EPS_HEAD_DIM,
    EPS_HEADS,
    EpsilonPrismParams,
)


def _rmsnorm(x: jax.Array, gain: jax.Array) -> jax.Array:
    ms = jnp.mean(x * x, axis=-1, keepdims=True)
    return x * lax.rsqrt(ms + jnp.float32(1.0e-5)) * gain


def _linear(
    x: jax.Array,
    w: jax.Array,
    b: jax.Array | None,
    *,
    use_bf16: bool,
    gemm_prec: lax.Precision,
) -> jax.Array:
    if use_bf16:
        y = jnp.matmul(
            x.astype(jnp.bfloat16),
            w.astype(jnp.bfloat16),
            preferred_element_type=jnp.float32,
        )
    else:
        y = jnp.matmul(x, w, precision=gemm_prec)
    return y if b is None else (y + b)


def _choose_batch_chunk(bsz: int, row_elems: int, max_elems: int) -> int:
    """Pick largest power-of-two batch chunk keeping temporary buffer <= max_elems."""
    if bsz <= 1 or bsz * row_elems <= max_elems:
        return bsz
    target = max(1, max_elems // max(row_elems, 1))
    chunk = 1
    while chunk * 2 <= target and chunk * 2 <= bsz:
        chunk *= 2
    return chunk


def _bf16_split_axis(x: jax.Array, n_splits: int, axis: int) -> jax.Array:
    """Decompose FP32 tensor into `n_splits` residual BF16 slices concatenated along `axis`.

    Multiplying exact 0/1 `bfloat16` one-hot indicators by residual BF16 slices runs in a single
    BF16 MXU pass while preserving 16-bit (`n_splits=2`, >TF32) or full 24-bit IEEE FP32
    (`n_splits=3`) mantissa precision after FP32 summation across slices.
    """
    rem = x
    slices: list[jax.Array] = []
    for _ in range(n_splits):
        s = rem.astype(jnp.bfloat16)
        slices.append(s)
        rem = rem - s.astype(jnp.float32)
    return slices[0] if n_splits == 1 else jnp.concatenate(slices, axis=axis)


def _sum_split_rows(x: jax.Array, rows: int, n_splits: int) -> jax.Array:
    """Sum `n_splits` row-stacked FP32 blocks `[n_splits * rows, N]` small-to-large."""
    acc = x[(n_splits - 1) * rows : n_splits * rows, :]
    for i in range(n_splits - 2, -1, -1):
        acc = x[i * rows : (i + 1) * rows, :] + acc
    return acc


def _sum_split_mid(x: jax.Array, mid: int, n_splits: int) -> jax.Array:
    """Sum `n_splits` axis-1-stacked FP32 blocks `[N, n_splits * mid, M]` small-to-large."""
    acc = x[:, (n_splits - 1) * mid : n_splits * mid, :]
    for i in range(n_splits - 2, -1, -1):
        acc = x[:, i * mid : (i + 1) * mid, :] + acc
    return acc


def _sum_split_last(x: jax.Array, width: int, n_splits: int) -> jax.Array:
    """Sum `n_splits` last-axis-stacked FP32 blocks `[..., n_splits * width]` small-to-large."""
    acc = x[..., (n_splits - 1) * width : n_splits * width]
    for i in range(n_splits - 2, -1, -1):
        acc = x[..., i * width : (i + 1) * width] + acc
    return acc


def _embed_and_project(
    cat: jax.Array,
    emb_spec: tuple[tuple[int, int], ...],
    field_oh: np.ndarray,
    flg_slices: tuple[tuple[int, int], ...],
    extras: tuple[jax.Array, ...],
    tab: jax.Array,
    proj_w: jax.Array,
    proj_b: jax.Array,
    *,
    use_bf16: bool,
    gemm_prec: lax.Precision,
    code_splits: int = 2,
) -> jax.Array:
    """Fuse categorical embedding lookup + linear projection into gather-free MXU matmuls.

    Pre-contracts the full embedding table `tab (R, D_emb)` with its per-field slices of
    `proj_w (n_emb * D_emb, 256)` via one single `[R, n_emb * D_emb] @ [n_emb * D_emb, 256]` dot
    (using static field ownership `field_oh`). Categorical one-hot indicators are exact `0/1`
    `bfloat16` contracted against residual BF16 splits of `w_emb` (`code_splits=2` > TF32, `3`
    exact FP32), cutting HBM traffic ~3x and eliminating `271 -> 384` f32 lane padding.
    """
    n_rows, emb_dim = int(tab.shape[0]), int(tab.shape[1])
    n_emb = len(emb_spec)
    out_dim = int(proj_w.shape[1])
    tab_exp = (jnp.asarray(field_oh)[:, :, None] * tab[:, None, :]).reshape(n_rows, n_emb * emb_dim)
    w_emb = jnp.matmul(tab_exp, proj_w[: n_emb * emb_dim], precision=lax.Precision.HIGHEST)
    oh_parts = [
        jax.nn.one_hot(jnp.clip(cat[..., col], 0, width - 1), width, dtype=jnp.bfloat16)
        for col, width in emb_spec
    ]
    if use_bf16:
        w_fused = jnp.concatenate([w_emb, proj_w[n_emb * emb_dim :]], axis=0)
        flg_parts = [cat[..., s:e].astype(jnp.bfloat16) for s, e in flg_slices]
        ext_parts = [e.astype(jnp.bfloat16) for e in extras]
        pack = jnp.concatenate([*oh_parts, *flg_parts, *ext_parts], axis=-1)
        y = jnp.matmul(
            pack,
            w_fused.astype(jnp.bfloat16),
            preferred_element_type=jnp.float32,
        )
        return y + proj_b

    oh_bf16 = jnp.concatenate(oh_parts, axis=-1)
    w_emb_sp = _bf16_split_axis(w_emb, code_splits, axis=1)
    y_emb_sp = jnp.matmul(oh_bf16, w_emb_sp, preferred_element_type=jnp.float32)
    y_emb = _sum_split_last(y_emb_sp, out_dim, code_splits) if code_splits > 1 else y_emb_sp

    cont_parts = [cat[..., s:e].astype(jnp.float32) for s, e in flg_slices] + list(extras)
    if not cont_parts:
        return y_emb + proj_b
    cont = cont_parts[0] if len(cont_parts) == 1 else jnp.concatenate(cont_parts, axis=-1)
    return y_emb + _linear(
        cont, proj_w[n_emb * emb_dim :], proj_b, use_bf16=False, gemm_prec=gemm_prec
    )


def _gather_1d_vpu(src: jax.Array, idx: jax.Array) -> jax.Array:
    """Gather `src[b, idx[b, i]]` via gather-free fused VPU reduction (exact for small N <= 96)."""
    n_src = src.shape[1]
    mask = idx[:, :, None] == jnp.arange(n_src, dtype=jnp.int32)[None, None, :]
    return jnp.sum(jnp.where(mask, src[:, None, :], jnp.zeros((), dtype=src.dtype)), axis=-1)


def _rel_bias_7nibble_chunk(
    rel_codes_q: jax.Array,
    rt_bf16_t: jax.Array,
    *,
    n_heads: int,
    n_splits: int,
) -> jax.Array:
    """Decode int16[B_c, Q, S, 2] 7-nibble codes into `[B_c, H, Q, S]` via single-pass MXU dot.

    Bitcasts/packs both int16 words into `uint32[N_c]`, extracts the 7 nibbles once (`[7, N_c]`,
    16x fewer shifts/masks than flat 112-wide shifting), expands to tile-full `bf16[112, N_c]`
    (14x8 sublanes, full 128 lanes, zero transpose), contracts against `rt_bf16_t [n_splits*H, 112]`,
    and sums residual BF16 splits in 2D before reshaping to `[B_c, H, Q, S]`.
    """
    bsz_c, q_len, s_len, _ = rel_codes_q.shape
    n_c = bsz_c * q_len * s_len
    # Avoid int16[..., 2] -> uint32 bitcast_convert_type (triggers TPU v6e SparseCore UserFatal).
    w0 = rel_codes_q[..., 0].reshape(n_c).astype(jnp.uint16).astype(jnp.uint32)
    w1 = rel_codes_q[..., 1].reshape(n_c).astype(jnp.uint16).astype(jnp.uint32)
    packed = jnp.bitwise_or(w0, w1 << jnp.uint32(16))
    nibbles = jnp.bitwise_and(packed[None, :] >> _REL_NIBBLE_SHIFTS[:, None], jnp.uint32(0xF))
    rel_oh = (nibbles[:, None, :] == _REL_NIBBLE_TARGETS[None, :, None]).astype(jnp.bfloat16)
    rel_oh_2d = rel_oh.reshape(_REL_VOCAB, n_c)
    out = lax.dot_general(
        rt_bf16_t,
        rel_oh_2d,
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    out_h = _sum_split_rows(out, n_heads, n_splits) if n_splits > 1 else out
    return out_h.reshape(n_heads, bsz_c, q_len, s_len).swapaxes(0, 1)


def _rel_bias_7nibble(
    rel_codes_q: jax.Array, rel_table: jax.Array, *, n_splits: int = 3
) -> jax.Array:
    """Decode packed int16[B, Q, S, 2] 7-nibble codes into head bias `[B, H, Q, S]`."""
    bsz, q_len, s_len, _ = rel_codes_q.shape
    n_heads = int(rel_table.shape[1])
    rt_bf16_t = _bf16_split_axis(rel_table.T, n_splits, axis=0)
    chunk = _choose_batch_chunk(bsz, q_len * s_len, _REL_CHUNK_MAX_ELEMS)
    if chunk >= bsz:
        return _rel_bias_7nibble_chunk(rel_codes_q, rt_bf16_t, n_heads=n_heads, n_splits=n_splits)

    n_full = bsz // chunk
    n_main = n_full * chunk
    rc_chunks = rel_codes_q[:n_main].reshape(n_full, chunk, q_len, s_len, 2)

    def _scan_body(_carry: None, rc_c: jax.Array) -> tuple[None, jax.Array]:
        return None, _rel_bias_7nibble_chunk(rc_c, rt_bf16_t, n_heads=n_heads, n_splits=n_splits)

    _, rb_chunks = lax.scan(_scan_body, None, rc_chunks)
    rb_main = rb_chunks.reshape(n_main, n_heads, q_len, s_len)
    if n_main == bsz:
        return rb_main
    rb_rem = _rel_bias_7nibble_chunk(
        rel_codes_q[n_main:], rt_bf16_t, n_heads=n_heads, n_splits=n_splits
    )
    return jnp.concatenate([rb_main, rb_rem], axis=0)


def _rel_self_attn(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    rb: jax.Array,
    k_valid: jax.Array,
    *,
    attn_prec: lax.Precision,
) -> jax.Array:
    """8-head x 16-dim 7-nibble relational self-attention matching eps_rel_attn_kernel."""
    bsz, q_len, _ = q.shape
    s_len = k.shape[1]
    qh = (q * jnp.float32(0.25)).reshape(bsz, q_len, EPS_HEADS, EPS_HEAD_DIM)
    kh = k.reshape(bsz, s_len, EPS_HEADS, EPS_HEAD_DIM)
    vh = v.reshape(bsz, s_len, EPS_HEADS, EPS_HEAD_DIM)

    dot = lax.dot_general(
        qh,
        kh,
        dimension_numbers=(((3,), (3,)), ((0, 2), (0, 2))),
        precision=attn_prec,
    )
    logits = dot + rb
    logits = jnp.where(k_valid[:, None, None, :], logits, jnp.float32(-1.0e30))
    weights = jax.nn.softmax(logits, axis=-1)
    out = lax.dot_general(
        weights,
        vh,
        dimension_numbers=(((3,), (1,)), ((0, 1), (0, 2))),
        precision=attn_prec,
    )
    return out.swapaxes(1, 2).reshape(bsz, q_len, EPS_ATTN_DIM)


def encode_states_xla(
    params: EpsilonPrismParams,
    round_cat: jax.Array,
    round_scalar: jax.Array,
    seat_cat: jax.Array,
    seat_scalar: jax.Array,
    tile_cat: jax.Array,
    event_cat: jax.Array,
    event_scalar: jax.Array,
    rel_attr: jax.Array | None,
    rel_codes: jax.Array | None,
    n_events: jax.Array,
    *,
    bsz: int,
    e_max: int,
    s_len: int,
    use_bf16: bool,
    gemm_prec: lax.Precision,
    code_splits: int,
    run_pallas: bool,
    interpret: bool,
) -> jax.Array:
    # 1. State Token Packing & Embeddings -> h0 [B, S, 256] (gather-free fused MXU)
    g_tok = _embed_and_project(
        round_cat,
        _EMB_SPEC_G,
        _EMB_FIELD_OH_G,
        _FLG_G_SLICES,
        (round_scalar.reshape(bsz, 1),),
        params.tab_g,
        params.proj_g_w,
        params.proj_g_b,
        use_bf16=use_bf16,
        gemm_prec=gemm_prec,
        code_splits=code_splits,
    )[:, None, :]
    p_tok = _embed_and_project(
        seat_cat,
        _EMB_SPEC_P,
        _EMB_FIELD_OH_P,
        _FLG_P_SLICES,
        (seat_scalar.reshape(bsz, 4, 2),),
        params.tab_p,
        params.proj_p_w,
        params.proj_p_b,
        use_bf16=use_bf16,
        gemm_prec=gemm_prec,
        code_splits=code_splits,
    )
    t_tok = _embed_and_project(
        tile_cat,
        _EMB_SPEC_T,
        _EMB_FIELD_OH_T,
        _FLG_T_SLICES,
        (),
        params.tab_t,
        params.proj_t_w,
        params.proj_t_b,
        use_bf16=use_bf16,
        gemm_prec=gemm_prec,
        code_splits=code_splits,
    )

    if e_max > 0:
        ev_valid = jnp.arange(e_max, dtype=jnp.int32)[None, :] < n_events[:, None]
        e_tok = _embed_and_project(
            event_cat,
            _EMB_SPEC_E,
            _EMB_FIELD_OH_E,
            _FLG_E_SLICES,
            (event_scalar.reshape(bsz, e_max, 1),),
            params.tab_e,
            params.proj_e_w,
            params.proj_e_b,
            use_bf16=use_bf16,
            gemm_prec=gemm_prec,
            code_splits=code_splits,
        )
        e_tok = jnp.where(ev_valid[:, :, None], e_tok, jnp.float32(0.0))
        h = jnp.concatenate([g_tok, p_tok, t_tok, e_tok], axis=1)
    else:
        h = jnp.concatenate([g_tok, p_tok, t_tok], axis=1)

    valid_seq = EPS_FIXED + n_events
    k_valid = jnp.arange(s_len, dtype=jnp.int32)[None, :] < valid_seq[:, None]

    rb0: jax.Array | None = None
    rb1: jax.Array | None = None
    if not run_pallas:
        rel_codes_xla = (
            rel_attr_to_rel_codes(rel_attr, valid_seq=valid_seq)
            if rel_attr is not None
            else rel_codes
        )
        assert rel_codes_xla is not None
        # Compute encoder0[:39] and encoder1[:39] 7-nibble biases in one fused pass.
        rel_both_table = jnp.concatenate([params.enc0_rel, params.enc1_rel], axis=1)  # [112, 16]
        rb_fixed = _rel_bias_7nibble(
            rel_codes_xla[:, :EPS_FIXED, :, :], rel_both_table, n_splits=code_splits
        )  # [B, 16, 39, S]
        rb0_head = rb_fixed[:, :EPS_HEADS, :, :]
        rb1 = rb_fixed[:, EPS_HEADS:, :, :]
        if e_max > 0:
            rb0_tail = _rel_bias_7nibble(
                rel_codes_xla[:, EPS_FIXED:, :, :], params.enc0_rel, n_splits=code_splits
            )
            rb0 = jnp.concatenate([rb0_head, rb0_tail], axis=2)
        else:
            rb0 = rb0_head

    # 2. encoder0 (all S queries attend to all S keys)
    x0 = _rmsnorm(h, params.enc0_attn_norm)
    qkv0 = _linear(x0, params.enc0_qkv_w, params.enc0_qkv_b, use_bf16=use_bf16, gemm_prec=gemm_prec)
    if run_pallas:
        attn0 = eps_rel_self_attn_pallas(
            qkv0[:, :, :128],
            qkv0[:, :, 128:256],
            qkv0[:, :, 256:384],
            k_valid,
            params.enc0_rel,
            rel_attr=rel_attr,
            rel_codes=rel_codes,
            attn_prec=gemm_prec,
            interpret=interpret,
        )
    else:
        assert rb0 is not None
        attn0 = _rel_self_attn(
            qkv0[:, :, :128],
            qkv0[:, :, 128:256],
            qkv0[:, :, 256:384],
            rb0,
            k_valid,
            attn_prec=gemm_prec,
        )
    h = h + _linear(
        attn0, params.enc0_out_w, params.enc0_out_b, use_bf16=use_bf16, gemm_prec=gemm_prec
    )
    f0 = _rmsnorm(h, params.enc0_ffn_norm)
    f0_mid = jax.nn.silu(
        _linear(f0, params.enc0_up_w, params.enc0_up_b, use_bf16=use_bf16, gemm_prec=gemm_prec)
    )
    h = h + _linear(
        f0_mid, params.enc0_down_w, params.enc0_down_b, use_bf16=use_bf16, gemm_prec=gemm_prec
    )

    # 3. encoder1 (fixed 39 queries attend to all S keys; Q computed only on fixed 39 tokens)
    h_fixed = h[:, :EPS_FIXED, :]
    x1 = _rmsnorm(h, params.enc1_attn_norm)
    q1 = _linear(
        x1[:, :EPS_FIXED, :],
        params.enc1_qkv_w[:, :128],
        params.enc1_qkv_b[:128],
        use_bf16=use_bf16,
        gemm_prec=gemm_prec,
    )
    kv1 = _linear(
        x1,
        params.enc1_qkv_w[:, 128:],
        params.enc1_qkv_b[128:],
        use_bf16=use_bf16,
        gemm_prec=gemm_prec,
    )
    if run_pallas:
        attn1 = eps_rel_self_attn_pallas(
            q1,
            kv1[:, :, :128],
            kv1[:, :, 128:256],
            k_valid,
            params.enc1_rel,
            rel_attr=rel_attr,
            rel_codes=None if rel_codes is None else rel_codes[:, :EPS_FIXED, :, :],
            attn_prec=gemm_prec,
            interpret=interpret,
        )
    else:
        assert rb1 is not None
        attn1 = _rel_self_attn(
            q1,
            kv1[:, :, :128],
            kv1[:, :, 128:256],
            rb1,
            k_valid,
            attn_prec=gemm_prec,
        )
    h_fixed = h_fixed + _linear(
        attn1, params.enc1_out_w, params.enc1_out_b, use_bf16=use_bf16, gemm_prec=gemm_prec
    )
    f1 = _rmsnorm(h_fixed, params.enc1_ffn_norm)
    f1_mid = jax.nn.silu(
        _linear(f1, params.enc1_up_w, params.enc1_up_b, use_bf16=use_bf16, gemm_prec=gemm_prec)
    )
    h_fixed = h_fixed + _linear(
        f1_mid, params.enc1_down_w, params.enc1_down_b, use_bf16=use_bf16, gemm_prec=gemm_prec
    )

    # 4. finalNorm -> states [B, 39, 256]
    states = _rmsnorm(h_fixed, params.final_gain)
    return states
