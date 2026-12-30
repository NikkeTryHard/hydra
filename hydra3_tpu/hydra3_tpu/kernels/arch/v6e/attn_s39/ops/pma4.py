"""PMA-4 packed-superblock pooling kernels and VJP wrappers."""

from __future__ import annotations

import math
from functools import partial

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu
from hydra3_tpu.kernels.arch.v6e.attn_s39.pack_utils import (
    _PMA4_VALID_16X128_NP,
    _choose_head_sb_tile,
)


def _pma4_sb_fwd_pallas(
    enc_2d: jax.Array,  # [n_sb * 128, W] bf16
    seeds_16w: jax.Array,  # [16, W] bf16 (3x tiled [4, W] + 4 zero rows)
    valid_16x128: jax.Array,  # [16, 128] f32
    *,
    n_sb: int,
    sb_tile: int,
    inv_sqrt_w: float,
    interpret: bool = False,
) -> jax.Array:
    """Single-pass HBM-read PMA-4 forward directly on 3-game packed `enc_sb [n_sb, 128, W]`."""
    W = enc_2d.shape[1]
    n_tiles = n_sb // sb_tile
    m_tile = sb_tile * 128

    def _fwd_kernel(enc_ref, seeds_ref, valid_ref, out_ref):
        seeds_16 = seeds_ref[...]
        valid_16 = valid_ref[...]
        is_val = valid_16 > 0.0
        neg_inf = jnp.full((16, 128), -1.0e9, dtype=jnp.float32)
        if sb_tile % 2 == 0:
            for p in range(sb_tile // 2):
                s0 = 2 * p
                r0 = s0 * 128
                enc_2 = enc_ref[r0 : r0 + 256, :]
                z_2 = (
                    lax.dot_general(
                        seeds_16,
                        enc_2,
                        (((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    * inv_sqrt_w
                )
                for sub_i in range(2):
                    enc_s = enc_2[sub_i * 128 : (sub_i + 1) * 128, :]
                    z_s = z_2[:, sub_i * 128 : (sub_i + 1) * 128]
                    z_m = jnp.where(is_val, z_s, neg_inf)
                    mx = jnp.max(z_m, axis=1, keepdims=True)
                    e = jnp.exp(z_m - mx) * valid_16
                    inv_s = lax.reciprocal(jnp.maximum(jnp.sum(e, axis=1, keepdims=True), 1.0e-30))
                    alpha_bf = (e * inv_s).astype(jnp.bfloat16)
                    out_ref[s0 + sub_i, :, :] = lax.dot_general(
                        alpha_bf,
                        enc_s,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    ).astype(jnp.bfloat16)
        else:
            for s in range(sb_tile):
                r0 = s * 128
                enc_s = enc_ref[r0 : r0 + 128, :]
                z_s = (
                    lax.dot_general(
                        seeds_16,
                        enc_s,
                        (((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    * inv_sqrt_w
                )
                z_m = jnp.where(is_val, z_s, neg_inf)
                mx = jnp.max(z_m, axis=1, keepdims=True)
                e = jnp.exp(z_m - mx) * valid_16
                inv_s = lax.reciprocal(jnp.maximum(jnp.sum(e, axis=1, keepdims=True), 1.0e-30))
                alpha_bf = (e * inv_s).astype(jnp.bfloat16)
                out_ref[s, :, :] = lax.dot_general(
                    alpha_bf, enc_s, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                ).astype(jnp.bfloat16)

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _fwd_kernel,
        name="hydra_pma4_sb_fwd",
        out_shape=jax.ShapeDtypeStruct((n_sb, 16, W), jnp.bfloat16),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((16, W), lambda i: (0, 0)),
            pl.BlockSpec((16, 128), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((sb_tile, 16, W), lambda i: (i, 0, 0)),
        compiler_params=make_tpu_compiler_params(
            ("parallel",), vmem_limit_mib=64, fuse_transposed_lhs=False, interpret=interpret
        ),
        interpret=interpret_arg,
    )(enc_2d, seeds_16w, valid_16x128)


def _pma4_sb_bwd_pallas(
    enc_2d: jax.Array,  # [n_sb * 128, W] bf16
    b16_in: jax.Array,  # [n_sb, 16, W] bf16 (rows 0..11 = d_pooled_sb, 12..15 = seeds)
    seeds_16w: jax.Array,  # [16, W] bf16
    valid_16x128: jax.Array,  # [16, 128] f32
    *,
    n_sb: int,
    sb_tile: int,
    inv_sqrt_w: float,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Single-pass HBM-read PMA-4 backward producing `(alpha_16, dz_8, d_seeds_16)` with zero `[n_sb,128,W]` write."""
    W = enc_2d.shape[1]
    n_tiles = n_sb // sb_tile
    m_tile = sb_tile * 128

    def _bwd_kernel(
        enc_ref,
        dp_ref,
        seeds_ref,
        valid_ref,
        alpha_out_ref,
        dz8_out_ref,
        dseeds_out_ref,
        dseeds_acc,
        dma_sem,
    ):
        pid = pl.program_id(0)

        @pl.when(pid == 0)
        def _init():
            dseeds_acc[...] = jnp.zeros((16, W), dtype=jnp.float32)

        seeds_16 = seeds_ref[...]
        valid_16 = valid_ref[...]
        is_val = valid_16 > 0.0
        neg_inf = jnp.full((16, 128), -1.0e9, dtype=jnp.float32)

        if sb_tile % 2 == 0:
            for p in range(sb_tile // 2):
                s0 = 2 * p
                r0 = s0 * 128
                enc_2 = enc_ref[r0 : r0 + 256, :]
                z_2 = (
                    lax.dot_general(
                        seeds_16,
                        enc_2,
                        (((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    * inv_sqrt_w
                )
                dz_pair = []
                for sub_i in range(2):
                    s = s0 + sub_i
                    enc_s = enc_2[sub_i * 128 : (sub_i + 1) * 128, :]
                    z_s = z_2[:, sub_i * 128 : (sub_i + 1) * 128]
                    z_m = jnp.where(is_val, z_s, neg_inf)
                    mx = jnp.max(z_m, axis=1, keepdims=True)
                    e = jnp.exp(z_m - mx) * valid_16
                    inv_s = lax.reciprocal(jnp.maximum(jnp.sum(e, axis=1, keepdims=True), 1.0e-30))
                    alpha_f = e * inv_s
                    alpha_out_ref[s, :, :] = alpha_f.astype(jnp.bfloat16)

                    dp_s = dp_ref[s, :, :]
                    d_alpha = lax.dot_general(
                        dp_s, enc_s, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                    )
                    dot_sm = jnp.sum(alpha_f * d_alpha, axis=1, keepdims=True)
                    dz_16 = alpha_f * (d_alpha - dot_sm) * inv_sqrt_w
                    dz8_out_ref[s, :, :] = (dz_16[0:8, :] + dz_16[8:16, :]).astype(jnp.bfloat16)
                    dz_pair.append(dz_16.astype(jnp.bfloat16))

                dz_2 = jnp.concatenate(dz_pair, axis=1)
                dseeds_acc[...] = dseeds_acc[...] + lax.dot_general(
                    dz_2, enc_2, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                )
        else:
            for s in range(sb_tile):
                r0 = s * 128
                enc_s = enc_ref[r0 : r0 + 128, :]
                z_s = (
                    lax.dot_general(
                        seeds_16,
                        enc_s,
                        (((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    * inv_sqrt_w
                )
                z_m = jnp.where(is_val, z_s, neg_inf)
                mx = jnp.max(z_m, axis=1, keepdims=True)
                e = jnp.exp(z_m - mx) * valid_16
                inv_s = lax.reciprocal(jnp.maximum(jnp.sum(e, axis=1, keepdims=True), 1.0e-30))
                alpha_f = e * inv_s
                alpha_out_ref[s, :, :] = alpha_f.astype(jnp.bfloat16)

                dp_s = dp_ref[s, :, :]
                d_alpha = lax.dot_general(
                    dp_s, enc_s, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                )
                dot_sm = jnp.sum(alpha_f * d_alpha, axis=1, keepdims=True)
                dz_16 = alpha_f * (d_alpha - dot_sm) * inv_sqrt_w
                dz8_out_ref[s, :, :] = (dz_16[0:8, :] + dz_16[8:16, :]).astype(jnp.bfloat16)
                dseeds_acc[...] = dseeds_acc[...] + lax.dot_general(
                    dz_16.astype(jnp.bfloat16),
                    enc_s,
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )

        @pl.when(pid == n_tiles - 1)
        def _flush():
            cp = pltpu.make_async_copy(dseeds_acc, dseeds_out_ref, dma_sem)
            cp.start()
            cp.wait()

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        name="hydra_pma4_sb_bwd",
        out_shape=(
            jax.ShapeDtypeStruct((n_sb, 16, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_sb, 8, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((16, W), jnp.float32),
        ),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((sb_tile, 16, W), lambda i: (i, 0, 0)),
            pl.BlockSpec((16, W), lambda i: (0, 0)),
            pl.BlockSpec((16, 128), lambda i: (0, 0)),
        ],
        out_specs=(
            pl.BlockSpec((sb_tile, 16, 128), lambda i: (i, 0, 0)),
            pl.BlockSpec((sb_tile, 8, 128), lambda i: (i, 0, 0)),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ),
        scratch_shapes=(
            pltpu.VMEM((16, W), jnp.float32),
            pltpu.SemaphoreType.DMA,
        ),
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",), vmem_limit_mib=64, fuse_transposed_lhs=False, interpret=interpret
        ),
        interpret=interpret_arg,
    )(enc_2d, b16_in, seeds_16w, valid_16x128)


@partial(jax.custom_vjp, nondiff_argnums=(2, 3))
def _pma4_sb_pool_pallas_impl(
    enc_sb: jax.Array,
    seeds: jax.Array,
    orig_B: int,
    interpret: bool,
) -> jax.Array:
    n_sb, s_sb, W = enc_sb.shape
    assert s_sb == 128 and W % 128 == 0
    sb_tile = _choose_head_sb_tile(n_sb)
    inv_sqrt_w = 1.0 / math.sqrt(float(W))
    enc_2d = enc_sb.astype(jnp.bfloat16).reshape(n_sb * 128, W)
    seeds_bf = seeds.astype(jnp.bfloat16)
    seeds_16w = jnp.concatenate(
        [seeds_bf, seeds_bf, seeds_bf, jnp.zeros((4, W), dtype=jnp.bfloat16)], axis=0
    )
    valid_16 = jnp.asarray(_PMA4_VALID_16X128_NP, dtype=jnp.float32)
    pooled_16 = _pma4_sb_fwd_pallas(
        enc_2d,
        seeds_16w,
        valid_16,
        n_sb=n_sb,
        sb_tile=sb_tile,
        inv_sqrt_w=inv_sqrt_w,
        interpret=interpret,
    )
    return pooled_16[:, :12, :].reshape(n_sb * 3, 4 * W)[:orig_B, :]


def _pma4_sb_pool_pallas_fwd(enc_sb: jax.Array, seeds: jax.Array, orig_B: int, interpret: bool):
    n_sb, s_sb, W = enc_sb.shape
    assert s_sb == 128 and W % 128 == 0
    sb_tile = _choose_head_sb_tile(n_sb)
    inv_sqrt_w = 1.0 / math.sqrt(float(W))
    enc_2d = enc_sb.astype(jnp.bfloat16).reshape(n_sb * 128, W)
    seeds_bf = seeds.astype(jnp.bfloat16)
    seeds_16w = jnp.concatenate(
        [seeds_bf, seeds_bf, seeds_bf, jnp.zeros((4, W), dtype=jnp.bfloat16)], axis=0
    )
    valid_16 = jnp.asarray(_PMA4_VALID_16X128_NP, dtype=jnp.float32)
    pooled_16 = _pma4_sb_fwd_pallas(
        enc_2d,
        seeds_16w,
        valid_16,
        n_sb=n_sb,
        sb_tile=sb_tile,
        inv_sqrt_w=inv_sqrt_w,
        interpret=interpret,
    )
    out = pooled_16[:, :12, :].reshape(n_sb * 3, 4 * W)[:orig_B, :]
    res = (
        enc_2d,
        seeds_bf,
        seeds_16w,
        jnp.empty((0,), dtype=enc_sb.dtype),
        jnp.empty((0,), dtype=seeds.dtype),
    )
    return out, res


def _pma4_sb_pool_pallas_bwd(orig_B: int, interpret: bool, res, g_pooled: jax.Array):
    enc_2d, seeds_bf, seeds_16w, enc_dt, seeds_dt = res
    W = enc_2d.shape[1]
    n_sb = enc_2d.shape[0] // 128
    sb_tile = _choose_head_sb_tile(n_sb)
    inv_sqrt_w = 1.0 / math.sqrt(float(W))

    pad_b = n_sb * 3 - orig_B
    gp_3 = jnp.pad(g_pooled, ((0, pad_b), (0, 0))) if pad_b > 0 else g_pooled
    dp_12 = gp_3.reshape(n_sb, 12, W).astype(jnp.bfloat16)
    # Pack [dp_12; seeds_bf] ONCE into B_16 [n_sb, 16, W] bf16 and reuse across both
    # `_pma4_sb_bwd_pallas` (rows 12..15 masked to 0 by valid_16) and the single K=16 d_enc dot!
    b_16 = jnp.concatenate([dp_12, jnp.broadcast_to(seeds_bf[None, :, :], (n_sb, 4, W))], axis=1)
    valid_16 = jnp.asarray(_PMA4_VALID_16X128_NP, dtype=jnp.float32)
    alpha_16, dz_8, d_seeds_16 = _pma4_sb_bwd_pallas(
        enc_2d,
        b_16,
        seeds_16w,
        valid_16,
        n_sb=n_sb,
        sb_tile=sb_tile,
        inv_sqrt_w=inv_sqrt_w,
        interpret=interpret,
    )
    d_seeds = (d_seeds_16[0:4, :] + d_seeds_16[4:8, :] + d_seeds_16[8:12, :]).astype(seeds_dt.dtype)
    # Single batched K=16 dot combines alpha^T @ dp_12 + dz^T @ seeds so XLA fuses it directly
    # into `add(d_enc_edit, d_enc_pma)` with ZERO standalone d_enc_z HBM write/read!
    dz_4 = dz_8[:, 0:4, :] + dz_8[:, 4:8, :]
    a_16 = jnp.concatenate([alpha_16[:, 0:12, :], dz_4], axis=1)
    d_enc_sb = lax.dot_general(
        a_16, b_16, (((1,), (1,)), ((0,), (0,))), preferred_element_type=jnp.float32
    ).astype(enc_dt.dtype)
    return d_enc_sb, d_seeds


_pma4_sb_pool_pallas_impl.defvjp(_pma4_sb_pool_pallas_fwd, _pma4_sb_pool_pallas_bwd)


def pma4_sb_pool_pallas(
    enc_sb: jax.Array,
    seeds: jax.Array,
    orig_B: int,
    *,
    interpret: bool = False,
) -> jax.Array:
    """Single-HBM-read PMA-4 pooling `[n_sb, 128, W] -> [orig_B, 4*W]` BF16 with fused K=16 VJP."""
    return _pma4_sb_pool_pallas_impl(enc_sb, seeds, int(orig_B), bool(interpret))
