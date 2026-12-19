"""Zero-spill Mosaic TPU v6e Pallas kernels for Hydra3 v7.2 B-Net v7.3 (S=12, D=384, H=6, F=768).

Eliminates two Round-2 XProf bottlenecks on Trillium TPU v6e-1:
1. `bnet_s12_causal_attn`: replaces XLA `[H, 12, 12, B]` causal attention (5.83 ms, 1,510 MB
   padding/inter-step HBM traffic) with a zero-padding 1.00x-tiled `[B*12, 3*D]` Pallas kernel
   using Wave-7 Zero-XLU transposed 2-chunk dual-head `[256, 256]` MXU pairing and
   FlashAttention-style recomputing backward (saves only `[B//32 * 4, H_pad, 128]` base-2 LSE =
   1.0 MiB at B=2048; Fwd VMEM ~3.1 MiB, Bwd VMEM ~6.0 MiB -> 0 spills).
2. `bnet_ffn_residual_selremat`: wraps our battle-tested zero-spill selective-remat FFN kernel
   (`ffn_selremat.make_ffn_fused_ar_op`, M=1, add_skip=True) directly on flattened `[B*S, D]`
   (Fwd VMEM ~6.4 MiB, Bwd VMEM ~13.8 MiB -> 0 VMEM spills, 0 HBM activation save for SwiGLU).
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from . import make_tpu_compiler_params, pl, pltpu
from .ffn_selremat import make_ffn_fused_ar_op

_LOG2E: float = 1.4426950408889634
_BNET_S: int = 12
_GAMES_PER_CHUNK: int = 8
_TOKENS_PER_CHUNK: int = _GAMES_PER_CHUNK * _BNET_S  # 96 = 12 * 8 sublanes
_CHUNKS_PER_BLOCK: int = 4
_GAMES_PER_BLOCK: int = _GAMES_PER_CHUNK * _CHUNKS_PER_BLOCK  # 32
_TOKENS_PER_BLOCK: int = _GAMES_PER_BLOCK * _BNET_S  # 384 = 3 * 128 tokens


def _build_causal_bias_t_8g() -> np.ndarray:
    """Build static `[128_key, 128_query]` FP32 transposed causal bias for 8 games of S=12."""
    bias_t = np.full((128, 128), -1.0e9, dtype=np.float32)
    for g in range(_GAMES_PER_CHUNK):
        base = g * _BNET_S
        for q_pos in range(_BNET_S):
            for k_pos in range(q_pos + 1):
                bias_t[base + k_pos, base + q_pos] = 0.0
    for pad_idx in range(_TOKENS_PER_CHUNK, 128):
        bias_t[pad_idx, pad_idx] = 0.0
    return bias_t


_CAUSAL_BIAS_T_8G_NP: np.ndarray = _build_causal_bias_t_8g()

_FFN_FUSED_AR_CACHE: dict[bool, Callable[..., Any]] = {}


def _get_ffn_fused_ar_op(*, interpret: bool) -> Callable[..., Any]:
    """Return process-cached `make_ffn_fused_ar_op` so JIT sees stable custom_vjp callables."""
    key = bool(interpret)
    op = _FFN_FUSED_AR_CACHE.get(key)
    if op is None:
        op = make_ffn_fused_ar_op(interpret=key)
        _FFN_FUSED_AR_CACHE[key] = op
    return op


def _init_2chunk_zero_blocks(q_mat: Any, k_mat: Any, v_mat: Any, do_mat: Any = None) -> None:
    """Zero static off-diagonal blocks of `[256, 256]` BF16 2-chunk x 2-head pairing matrices."""
    z128 = jnp.zeros((128, 128), dtype=jnp.bfloat16)
    z64 = jnp.zeros((64, 128), dtype=jnp.bfloat16)
    q_mat[0:128, 128:256] = z128
    q_mat[128:256, 0:128] = z128
    k_mat[0:64, 128:256] = z64
    k_mat[64:128, 0:128] = z64
    k_mat[128:192, 128:256] = z64
    k_mat[192:256, 0:128] = z64
    v_mat[0:64, 128:256] = z64
    v_mat[64:128, 0:128] = z64
    v_mat[128:192, 128:256] = z64
    v_mat[192:256, 0:128] = z64
    if do_mat is not None:
        do_mat[0:128, 128:256] = z128
        do_mat[128:256, 0:128] = z128


def _pack_kv_2chunk(dst_mat: Any, a_t128: jax.Array, b_t128: jax.Array) -> None:
    """Place 2-chunk x 2-head `[128_2h, 128_tok]` tiles into block-diagonal `[256, 256]`."""
    dst_mat[0:64, 0:128] = a_t128[0:64, :]
    dst_mat[64:128, 128:256] = a_t128[64:128, :]
    dst_mat[128:192, 0:128] = b_t128[0:64, :]
    dst_mat[192:256, 128:256] = b_t128[64:128, :]


def _store_kv_grad_2chunk(
    dqkv_ref: Any, src_buf: Any, col_off: int, tok_a: int, tok_b: int
) -> None:
    """Extract 2-chunk x 2-head BF16 grad from `[256, 256]` FP32 buffer into `dqkv_ref`."""
    for c_off, tok_off in ((0, tok_a), (128, tok_b)):
        g0 = src_buf[c_off : c_off + 64, 0:128].astype(jnp.bfloat16)
        g1 = src_buf[c_off + 64 : c_off + 128, 128:256].astype(jnp.bfloat16)
        g_tok = jnp.swapaxes(jnp.concatenate([g0, g1], axis=0), 0, 1)
        dqkv_ref[tok_off : tok_off + _TOKENS_PER_CHUNK, col_off : col_off + 128] = g_tok[
            0:_TOKENS_PER_CHUNK, :
        ]


def _store_diag_2chunk(dst_ref: Any, src_buf: Any, col_off: int, tok_a: int, tok_b: int) -> None:
    """Extract diagonal `[128_2h, 128_tok]` tiles for chunks `(a, b)` into `dst_ref`."""
    for c_off, tok_off in ((0, tok_a), (128, tok_b)):
        tok = jnp.swapaxes(
            src_buf[c_off : c_off + 128, c_off : c_off + 128].astype(jnp.bfloat16), 0, 1
        )
        dst_ref[tok_off : tok_off + _TOKENS_PER_CHUNK, col_off : col_off + 128] = tok[
            0:_TOKENS_PER_CHUNK, :
        ]


def _can_use_attn_pallas(qkv_bf16: jax.Array, n_heads: int) -> bool:
    """Return True iff `qkv_bf16` matches the zero-padding Mosaic TPU v6e S=12 layout."""
    if qkv_bf16.ndim != 3:
        return False
    B, S, three_d = qkv_bf16.shape
    if B <= 0 or (B % _GAMES_PER_BLOCK) != 0 or S != _BNET_S:
        return False
    if three_d <= 0 or (three_d % 3) != 0 or (three_d % 128) != 0:
        return False
    D = three_d // 3
    if D % 128 != 0 or n_heads <= 0 or (D % n_heads) != 0:
        return False
    return (D // n_heads) == 64


def _bnet_s12_causal_attn_xla(qkv_bf16: jax.Array, *, n_heads: int, scale: float) -> jax.Array:
    """Exact XLA causal multi-head attention fallback matching `bnet_tpu.py` math."""
    B, S, three_d = qkv_bf16.shape
    D = three_d // 3
    HD = D // n_heads
    qkv = qkv_bf16.astype(jnp.bfloat16).reshape(B, S, 3, n_heads, HD)
    q = qkv[:, :, 0, :, :]
    k = qkv[:, :, 1, :, :]
    v = qkv[:, :, 2, :, :]
    scores = lax.dot_general(
        q,
        k,
        dimension_numbers=(((3,), (3,)), ((0, 2), (0, 2))),
        preferred_element_type=jnp.float32,
    ) * jnp.float32(scale)
    causal = jnp.tril(jnp.ones((S, S), dtype=jnp.bool_))[None, None, :, :]
    safe_scores = jnp.where(causal, scores, jnp.float32(-1.0e30))
    mx = jnp.max(safe_scores, axis=-1, keepdims=True)
    exp_v = jnp.where(causal, jnp.exp(jnp.where(causal, scores - mx, jnp.float32(-1.0e30))), 0.0)
    probs = (
        exp_v / jnp.maximum(jnp.sum(exp_v, axis=-1, keepdims=True), jnp.float32(1.0e-30))
    ).astype(jnp.bfloat16)
    out_bhqd = lax.dot_general(
        probs,
        v,
        dimension_numbers=(((3,), (1,)), ((0, 1), (0, 2))),
        preferred_element_type=jnp.float32,
    )
    return jnp.transpose(out_bhqd, (0, 2, 1, 3)).reshape(B, S, D).astype(jnp.bfloat16)


def _bnet_s12_causal_attn_fwd_pallas(
    qkv_2d: jax.Array,  # [B * 12, 3 * D] bf16
    bias_t_128: jax.Array,  # [128, 128] f32
    *,
    n_heads: int,
    scale: float,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Zero-XLU 2-chunk x 2-head `[256, 256]` MXU causal attention forward on `[B*12, 3*D]`."""
    M_tot, three_d = qkv_2d.shape
    D = three_d // 3
    num_blocks = M_tot // _TOKENS_PER_BLOCK
    H = int(n_heads)
    H_pad = ((H + 7) // 8) * 8
    n_pairs = H // 2
    scale_log2 = float(scale) * _LOG2E

    def _fwd_kernel(qkv_ref, bias_ref, out_ref, lse_ref, q_mat, k_mat, v_mat, s_buf, pT_buf):
        bias_t = bias_ref[...]
        z32 = jnp.zeros((32, 128), dtype=jnp.bfloat16)
        _init_2chunk_zero_blocks(q_mat, k_mat, v_mat)

        def _load_t128(tok_off: int, col_off: int) -> jax.Array:
            x96 = qkv_ref[tok_off : tok_off + _TOKENS_PER_CHUNK, col_off : col_off + 128]
            return jnp.swapaxes(jnp.concatenate([x96, z32], axis=0), 0, 1)

        for pair_c in range(2):
            chunk_a = 2 * pair_c
            chunk_b = chunk_a + 1
            tok_a = chunk_a * _TOKENS_PER_CHUNK
            tok_b = chunk_b * _TOKENS_PER_CHUNK
            lse_a: list[jax.Array] = []
            lse_b: list[jax.Array] = []

            for p in range(n_pairs):
                c0 = p * 128
                q_mat[0:128, 0:128] = _load_t128(tok_a, c0)
                q_mat[128:256, 128:256] = _load_t128(tok_b, c0)

                _pack_kv_2chunk(k_mat, _load_t128(tok_a, D + c0), _load_t128(tok_b, D + c0))

                s_buf[...] = lax.dot_general(
                    k_mat[...],
                    q_mat[...],
                    (((0,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )

                for c_off, h_off, lse_dst in (
                    (0, 0, lse_a),
                    (0, 128, lse_a),
                    (128, 0, lse_b),
                    (128, 128, lse_b),
                ):
                    st = s_buf[h_off : h_off + 128, c_off : c_off + 128] * scale_log2 + bias_t
                    mx = jnp.max(st, axis=0, keepdims=True)
                    e = jnp.exp2(st - mx)
                    sm = jnp.sum(e, axis=0, keepdims=True)
                    lse_dst.append((mx + jnp.log2(sm))[0, :])
                    pT_buf[h_off : h_off + 128, c_off : c_off + 128] = (
                        e * lax.reciprocal(sm)
                    ).astype(jnp.bfloat16)

                _pack_kv_2chunk(v_mat, _load_t128(tok_a, 2 * D + c0), _load_t128(tok_b, 2 * D + c0))

                s_buf[...] = lax.dot_general(
                    v_mat[...],
                    pT_buf[...],
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )

                _store_diag_2chunk(out_ref, s_buf, c0, tok_a, tok_b)

            while len(lse_a) < H_pad:
                lse_a.append(jnp.zeros((128,), dtype=jnp.float32))
                lse_b.append(jnp.zeros((128,), dtype=jnp.float32))
            lse_ref[chunk_a, :, :] = jnp.stack(lse_a, axis=0)
            lse_ref[chunk_b, :, :] = jnp.stack(lse_b, axis=0)

    scratch = (
        pltpu.VMEM((256, 256), jnp.bfloat16),  # q_mat
        pltpu.VMEM((256, 256), jnp.bfloat16),  # k_mat
        pltpu.VMEM((256, 256), jnp.bfloat16),  # v_mat
        pltpu.VMEM((256, 256), jnp.float32),  # s_buf
        pltpu.VMEM((256, 256), jnp.bfloat16),  # pT_buf
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _fwd_kernel,
        name="hydra_bnet_s12_attn_fwd",
        out_shape=(
            jax.ShapeDtypeStruct((M_tot, D), jnp.bfloat16),
            jax.ShapeDtypeStruct((num_blocks * _CHUNKS_PER_BLOCK, H_pad, 128), jnp.float32),
        ),
        grid=(num_blocks,),
        in_specs=[
            pl.BlockSpec((_TOKENS_PER_BLOCK, three_d), lambda i: (i, 0)),
            pl.BlockSpec((128, 128), lambda i: (0, 0)),
        ],
        out_specs=(
            pl.BlockSpec((_TOKENS_PER_BLOCK, D), lambda i: (i, 0)),
            pl.BlockSpec((_CHUNKS_PER_BLOCK, H_pad, 128), lambda i: (i, 0, 0)),
        ),
        scratch_shapes=scratch,
        compiler_params=make_tpu_compiler_params(
            ("parallel",), vmem_limit_mib=64, fuse_transposed_lhs=True, interpret=interpret
        ),
        interpret=interpret_arg,
    )(qkv_2d, bias_t_128)


def _bnet_s12_causal_attn_bwd_pallas(
    qkv_2d: jax.Array,  # [B * 12, 3 * D] bf16
    out_2d: jax.Array,  # [B * 12, D] bf16
    lse_log2: jax.Array,  # [num_blocks * 4, H_pad, 128] f32
    dout_2d: jax.Array,  # [B * 12, D] bf16
    bias_t_128: jax.Array,  # [128, 128] f32
    *,
    n_heads: int,
    scale: float,
    interpret: bool = False,
) -> jax.Array:
    """Zero-XLU FlashAttention recomputing backward writing `dqkv [B*12, 3*D]` directly."""
    M_tot, three_d = qkv_2d.shape
    D = three_d // 3
    num_blocks = M_tot // _TOKENS_PER_BLOCK
    H = int(n_heads)
    H_pad = int(lse_log2.shape[1])
    n_pairs = H // 2
    scale_f = float(scale)
    scale_log2 = scale_f * _LOG2E

    def _bwd_kernel(qkv_ref, out_ref, lse_ref, dout_ref, bias_ref, dqkv_ref, *scratch_refs):
        q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pTf_buf, pT_buf, D_buf = scratch_refs
        bias_t = bias_ref[...]
        z32 = jnp.zeros((32, 128), dtype=jnp.bfloat16)
        _init_2chunk_zero_blocks(q_mat, k_mat, v_mat, do_mat)

        def _load_t128(ref: Any, tok_off: int, col_off: int) -> jax.Array:
            x96 = ref[tok_off : tok_off + _TOKENS_PER_CHUNK, col_off : col_off + 128]
            return jnp.swapaxes(jnp.concatenate([x96, z32], axis=0), 0, 1)

        for pair_c in range(2):
            chunk_a = 2 * pair_c
            chunk_b = chunk_a + 1
            tok_a = chunk_a * _TOKENS_PER_CHUNK
            tok_b = chunk_b * _TOKENS_PER_CHUNK
            lse_a = lse_ref[chunk_a, :, :]
            lse_b = lse_ref[chunk_b, :, :]

            for p in range(n_pairs):
                h0 = 2 * p
                h1 = h0 + 1
                c0 = p * 128

                q_mat[0:128, 0:128] = _load_t128(qkv_ref, tok_a, c0)
                q_mat[128:256, 128:256] = _load_t128(qkv_ref, tok_b, c0)

                _pack_kv_2chunk(
                    k_mat, _load_t128(qkv_ref, tok_a, D + c0), _load_t128(qkv_ref, tok_b, D + c0)
                )
                _pack_kv_2chunk(
                    v_mat,
                    _load_t128(qkv_ref, tok_a, 2 * D + c0),
                    _load_t128(qkv_ref, tok_b, 2 * D + c0),
                )

                # Zero-XLU D = sum(dout * out, axis=0) over 64 sublanes (<= 18 VREGs)
                for c_i, c_off, tok_off in ((0, 0, tok_a), (1, 128, tok_b)):
                    o_t = _load_t128(out_ref, tok_off, c0)
                    do_t = _load_t128(dout_ref, tok_off, c0)
                    do_mat[c_off : c_off + 128, c_off : c_off + 128] = do_t
                    for hi in (0, 1):
                        r0 = hi * 64
                        r1 = r0 + 64
                        d_h = jnp.sum(
                            do_t[r0:r1, :].astype(jnp.float32) * o_t[r0:r1, :].astype(jnp.float32),
                            axis=0,
                            keepdims=True,
                        )
                        d_slot = (c_i * 2 + hi) * 8
                        D_buf[d_slot : d_slot + 8, :] = jnp.broadcast_to(d_h, (8, 128))

                # MXU 1: Recompute S_T = k_mat^T @ q_mat -> P_T = exp2(S_T * scale_log2 + bias - lse)
                s_buf[...] = lax.dot_general(
                    k_mat[...],
                    q_mat[...],
                    (((0,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                for c_off, h_off, h_idx, lse_c in (
                    (0, 0, h0, lse_a),
                    (0, 128, h1, lse_a),
                    (128, 0, h0, lse_b),
                    (128, 128, h1, lse_b),
                ):
                    st = s_buf[h_off : h_off + 128, c_off : c_off + 128] * scale_log2 + bias_t
                    pTf = jnp.exp2(st - lse_c[h_idx, :][None, :])
                    pTf_buf[h_off : h_off + 128, c_off : c_off + 128] = pTf
                    pT_buf[h_off : h_off + 128, c_off : c_off + 128] = pTf.astype(jnp.bfloat16)

                # MXU 2 & 3 (Concurrent Dual-MXU): dV = do_mat @ pT_buf^T || dP_T = v_mat^T @ do_mat
                do_m = do_mat[...]
                dv_buf[...] = lax.dot_general(
                    do_m, pT_buf[...], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                )
                s_buf[...] = lax.dot_general(
                    v_mat[...], do_m, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
                )

                _store_kv_grad_2chunk(dqkv_ref, dv_buf, 2 * D + c0, tok_a, tok_b)

                # Half-quadrant dS_T = P_T * (dP_T - D) * scale ([64, 128] -> peak <= 24 VREGs)
                for c_off, h_off, d_slot in (
                    (0, 0, 0),
                    (0, 128, 8),
                    (128, 0, 16),
                    (128, 128, 24),
                ):
                    D_8 = D_buf[d_slot : d_slot + 8, :]
                    for half in (0, 64):
                        p_h = pTf_buf[h_off + half : h_off + half + 64, c_off : c_off + 128]
                        dp_h = s_buf[h_off + half : h_off + half + 64, c_off : c_off + 128]
                        ds_h = p_h * (dp_h.reshape(8, 8, 128) - D_8[None, :, :]).reshape(64, 128)
                        pT_buf[h_off + half : h_off + half + 64, c_off : c_off + 128] = (
                            ds_h * scale_f
                        ).astype(jnp.bfloat16)

                # MXU 4 & 5 (Concurrent Dual-MXU): dQ = k_mat @ dsT || dK = q_mat @ dsT^T
                dsT_m = pT_buf[...]
                s_buf[...] = lax.dot_general(
                    k_mat[...], dsT_m, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                )
                dv_buf[...] = lax.dot_general(
                    q_mat[...], dsT_m, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                )

                _store_diag_2chunk(dqkv_ref, s_buf, c0, tok_a, tok_b)
                _store_kv_grad_2chunk(dqkv_ref, dv_buf, D + c0, tok_a, tok_b)

    scratch = (
        pltpu.VMEM((256, 256), jnp.bfloat16),  # q_mat
        pltpu.VMEM((256, 256), jnp.bfloat16),  # k_mat
        pltpu.VMEM((256, 256), jnp.bfloat16),  # v_mat
        pltpu.VMEM((256, 256), jnp.bfloat16),  # do_mat
        pltpu.VMEM((256, 256), jnp.float32),  # s_buf
        pltpu.VMEM((256, 256), jnp.float32),  # dv_buf
        pltpu.VMEM((256, 256), jnp.float32),  # pTf_buf
        pltpu.VMEM((256, 256), jnp.bfloat16),  # pT_buf (reused for dsT_buf)
        pltpu.VMEM((32, 128), jnp.float32),  # D_buf
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        name="hydra_bnet_s12_attn_bwd",
        out_shape=jax.ShapeDtypeStruct((M_tot, three_d), jnp.bfloat16),
        grid=(num_blocks,),
        in_specs=[
            pl.BlockSpec((_TOKENS_PER_BLOCK, three_d), lambda i: (i, 0)),
            pl.BlockSpec((_TOKENS_PER_BLOCK, D), lambda i: (i, 0)),
            pl.BlockSpec((_CHUNKS_PER_BLOCK, H_pad, 128), lambda i: (i, 0, 0)),
            pl.BlockSpec((_TOKENS_PER_BLOCK, D), lambda i: (i, 0)),
            pl.BlockSpec((128, 128), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((_TOKENS_PER_BLOCK, three_d), lambda i: (i, 0)),
        scratch_shapes=scratch,
        compiler_params=make_tpu_compiler_params(
            ("parallel",), vmem_limit_mib=64, fuse_transposed_lhs=True, interpret=interpret
        ),
        interpret=interpret_arg,
    )(qkv_2d, out_2d, lse_log2, dout_2d, bias_t_128)


@partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3))
def _bnet_s12_causal_attn_pallas_op(
    qkv_bf16: jax.Array, n_heads: int, scale: float, interpret: bool
) -> jax.Array:
    B, S, three_d = qkv_bf16.shape
    D = three_d // 3
    qkv_2d = qkv_bf16.astype(jnp.bfloat16).reshape(B * S, three_d)
    bias_t = jnp.asarray(_CAUSAL_BIAS_T_8G_NP, dtype=jnp.float32)
    out_2d, _ = _bnet_s12_causal_attn_fwd_pallas(
        qkv_2d, bias_t, n_heads=n_heads, scale=scale, interpret=interpret
    )
    return out_2d.reshape(B, S, D)


def _bnet_s12_causal_attn_pallas_fwd(
    qkv_bf16: jax.Array, n_heads: int, scale: float, interpret: bool
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
    B, S, three_d = qkv_bf16.shape
    D = three_d // 3
    qkv_2d = qkv_bf16.astype(jnp.bfloat16).reshape(B * S, three_d)
    bias_t = jnp.asarray(_CAUSAL_BIAS_T_8G_NP, dtype=jnp.float32)
    out_2d, lse_log2 = _bnet_s12_causal_attn_fwd_pallas(
        qkv_2d, bias_t, n_heads=n_heads, scale=scale, interpret=interpret
    )
    dt_qkv = jnp.empty((0,), dtype=qkv_bf16.dtype)
    return out_2d.reshape(B, S, D), (qkv_2d, out_2d, lse_log2, dt_qkv)


def _bnet_s12_causal_attn_pallas_bwd(
    n_heads: int,
    scale: float,
    interpret: bool,
    res: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    dout: jax.Array,
) -> tuple[jax.Array]:
    qkv_2d, out_2d, lse_log2, dt_qkv = res
    B, S, D = dout.shape
    dout_2d = dout.astype(jnp.bfloat16).reshape(B * S, D)
    bias_t = jnp.asarray(_CAUSAL_BIAS_T_8G_NP, dtype=jnp.float32)
    dqkv_2d = _bnet_s12_causal_attn_bwd_pallas(
        qkv_2d, out_2d, lse_log2, dout_2d, bias_t, n_heads=n_heads, scale=scale, interpret=interpret
    )
    return (dqkv_2d.reshape(B, S, 3 * D).astype(dt_qkv.dtype),)


_bnet_s12_causal_attn_pallas_op.defvjp(
    _bnet_s12_causal_attn_pallas_fwd, _bnet_s12_causal_attn_pallas_bwd
)


def bnet_s12_causal_attn(
    qkv_bf16: jax.Array,
    *,
    n_heads: int,
    scale: float,
    interpret: bool = False,
) -> jax.Array:
    """Zero-padding causal multi-head attention for B-Net v7.3 (`[B, 12, 3*D] -> [B, 12, D]`)."""
    use_pallas = (jax.default_backend() == "tpu" or interpret) and _can_use_attn_pallas(
        qkv_bf16, n_heads
    )
    if use_pallas:
        return _bnet_s12_causal_attn_pallas_op(
            qkv_bf16, int(n_heads), float(scale), bool(interpret)
        )
    return _bnet_s12_causal_attn_xla(qkv_bf16, n_heads=int(n_heads), scale=float(scale))


def _normalize_ffn_weights(
    wup: jax.Array, wdown: jax.Array, d_model: int
) -> tuple[jax.Array, jax.Array, int]:
    """Normalize `(wup, wdown)` to `([2*F, D], [D, F])` matching `bnet_tpu.py` & `ffn_selremat`."""
    if wup.ndim != 2 or wdown.ndim != 2:
        raise ValueError(f"Expected 2D FFN weights, got wup={wup.shape}, wdown={wdown.shape}")
    if wup.shape[1] == d_model and wdown.shape[0] == d_model and wup.shape[0] == 2 * wdown.shape[1]:
        return wup, wdown, int(wdown.shape[1])
    if wup.shape[0] == d_model and wdown.shape[1] == d_model and wup.shape[1] == 2 * wdown.shape[0]:
        return jnp.swapaxes(wup, 0, 1), jnp.swapaxes(wdown, 0, 1), int(wdown.shape[0])
    raise ValueError(
        f"Incompatible FFN weight shapes for D={d_model}: wup={wup.shape}, wdown={wdown.shape} "
        "(expected ([2*F, D], [D, F]) or ([D, 2*F], [F, D]))"
    )


def _bnet_ffn_residual_xla(
    x_bf16: jax.Array,
    norm_g: jax.Array,
    w_gu: jax.Array,  # [2 * F, D]
    w_dn: jax.Array,  # [D, F]
    *,
    eps: float,
) -> jax.Array:
    """Exact XLA fallback matching `ffn_selremat` Pallas math (BF16 `norm_g` + SwiGLU + ResAdd)."""
    x_bf = x_bf16.astype(jnp.bfloat16)
    xf = x_bf.astype(jnp.float32)
    rstd = lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + jnp.float32(eps))
    # P1-01: quantize `norm_g` to BF16 in forward to match TPU `ffn_selremat` bit-for-bit,
    # using straight-through so FP32 training gradients remain unbiased.
    g_f = norm_g.astype(jnp.float32)
    g_q = g_f + lax.stop_gradient(g_f.astype(jnp.bfloat16).astype(jnp.float32) - g_f)
    h2 = (xf * rstd * g_q).astype(jnp.bfloat16)
    gu = lax.dot_general(
        h2,
        w_gu.astype(jnp.bfloat16),
        dimension_numbers=(((h2.ndim - 1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(jnp.bfloat16)
    gate, up = jnp.split(gu, 2, axis=-1)
    g_f = gate.astype(jnp.float32)
    act = (g_f * jax.nn.sigmoid(g_f) * up.astype(jnp.float32)).astype(jnp.bfloat16)
    delta = lax.dot_general(
        act,
        w_dn.astype(jnp.bfloat16),
        dimension_numbers=(((act.ndim - 1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    return (xf + delta).astype(jnp.bfloat16)


def bnet_ffn_residual_selremat(
    x_bf16: jax.Array,
    norm_g: jax.Array,
    wup: jax.Array,
    wdown: jax.Array,
    *,
    eps: float = 1.0e-5,
    interpret: bool = False,
) -> jax.Array:
    """Zero-spill fused RMSNorm + SwiGLU FFN + residual add via `ffn_selremat` Pallas on TPU.

    Accepts both native `bnet_tpu.py` `[out, in]` weights (`wup: [2*F, D]`, `wdown: [D, F]`,
    zero-transpose path) and `[in, out]` weights (`wup: [D, 2*F]`, `wdown: [F, D]`).
    """
    orig_shape = x_bf16.shape
    D = int(orig_shape[-1])
    w_gu, w_dn, F = _normalize_ffn_weights(wup, wdown, D)
    m_raw = int(x_bf16.size // D)
    use_pallas = (
        (jax.default_backend() == "tpu" or interpret)
        and D % 128 == 0
        and F % 128 == 0
        and m_raw >= 128
    )
    if not use_pallas:
        return _bnet_ffn_residual_xla(x_bf16, norm_g, w_gu, w_dn, eps=float(eps))

    # Flatten to 2D `[B*S, D]` so `ffn_selremat` never enables the 3D S=128 117/128 pad mask.
    x_2d = x_bf16.reshape(m_raw, D)
    q_dummy = jnp.zeros((D,), dtype=jnp.bfloat16)
    fused_op = _get_ffn_fused_ar_op(interpret=bool(interpret))
    y_2d = fused_op((x_2d,), q_dummy, norm_g, w_gu, w_dn, float(eps), True)
    return y_2d.reshape(orig_shape)


__all__ = ["bnet_ffn_residual_selremat", "bnet_s12_causal_attn"]
