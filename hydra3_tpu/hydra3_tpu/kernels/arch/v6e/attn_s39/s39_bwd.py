"""Wave-7 zero-XLU fused AttnRes + RMSNorm + 2-SB dual-head attention backward Pallas launcher."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu
from hydra3_tpu.kernels.arch.v6e.attn_s39.attn3_ar_bwd import _make_attn3_bwd_kernel
from hydra3_tpu.kernels.arch.v6e.attn_s39.pack_utils import _LOG2E


def _attn3_fused_ar_bwd_pallas(
    srcs_pad: tuple[jax.Array, ...],  # M x [n_sb * 128, W] bf16 (n_sb EVEN!)
    dy_pad: jax.Array,  # [n_sb * 128, W] bf16 (117/128 masked INSIDE kernel!)
    lse_log2: jax.Array,  # [n_sb, H_pad, 128] f32
    q_ar_8w: jax.Array,  # [8, W] bf16
    gpa_8w: jax.Array,  # [8, W] bf16
    w_qgkv: jax.Array,  # [4W, W] bf16
    gq_t_128: jax.Array,  # [W, 128] bf16
    gk_t_128: jax.Array,  # [W, 128] bf16
    b_h_T_log2: jax.Array,  # [H, 128_key, 128_query] f32
    w_o: jax.Array,  # [W, W] bf16
    *,
    H: int,
    eps: float,
    sb_per_tile: int,
    add_skip: bool,
    interpret: bool = False,
):
    M = len(srcs_pad)
    M_pad, W = srcs_pad[0].shape
    n_sb = M_pad // 128
    assert n_sb % 2 == 0 and sb_per_tile % 2 == 0 and W % 128 == 0
    n_tiles = n_sb // sb_per_tile
    m_tile = sb_per_tile * 128
    n_pairs_sb = sb_per_tile // 2
    H_pad = lse_log2.shape[1]
    n_pairs = H // 2
    inv_w = 1.0 / float(W)
    inv64 = 1.0 / 64.0
    scale_log2 = 0.125 * _LOG2E
    v_ar = 32
    n_meta = 1 if M == 1 else (1 + 3 * M)

    _bwd_kernel = _make_attn3_bwd_kernel(
        M=M,
        v_ar=v_ar,
        n_pairs_sb=n_pairs_sb,
        W=W,
        inv_w=inv_w,
        eps=eps,
        n_pairs=n_pairs,
        inv64=inv64,
        scale_log2=scale_log2,
        add_skip=add_skip,
        n_tiles=n_tiles,
        H=H,
    )

    in_specs = [pl.BlockSpec((m_tile, W), lambda i: (i, 0)) for _ in range(M)]
    in_specs.extend(
        [
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((sb_per_tile, H_pad, 128), lambda i: (i, 0, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((4 * W, W), lambda i: (0, 0)),
            pl.BlockSpec((W, 128), lambda i: (0, 0)),
            pl.BlockSpec((W, 128), lambda i: (0, 0)),
            pl.BlockSpec((H, 128, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((W, W), lambda i: (0, 0)),
        ]
    )
    out_shapes = tuple(jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16) for _ in range(M)) + (
        jax.ShapeDtypeStruct((8, W), jnp.float32),
        jax.ShapeDtypeStruct((8, W), jnp.float32),
        jax.ShapeDtypeStruct((W, 4 * W), jnp.float32),
        jax.ShapeDtypeStruct((W, 128), jnp.float32),
        jax.ShapeDtypeStruct((W, 128), jnp.float32),
        jax.ShapeDtypeStruct((H, 128, 128), jnp.float32),
        jax.ShapeDtypeStruct((W, W), jnp.float32),
    )
    out_specs = tuple(pl.BlockSpec((m_tile, W), lambda i: (i, 0)) for _ in range(M)) + (
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
    )
    scratch = (
        pltpu.VMEM((8, W), jnp.float32),  # dqar_acc
        pltpu.VMEM((8, W), jnp.float32),  # dgpa_acc
        pltpu.VMEM((W, 4 * W), jnp.float32),  # dwqgkv_t_acc
        pltpu.VMEM((W, 128), jnp.float32),  # dgqt_acc
        pltpu.VMEM((W, 128), jnp.float32),  # dgkt_acc
        pltpu.VMEM((H, 128, 128), jnp.float32),  # dssum_acc
        pltpu.VMEM((W, W), jnp.float32),  # dwo_acc
        pltpu.VMEM((256, W), jnp.float32),  # xin_sub
        pltpu.VMEM((256, W), jnp.bfloat16),  # ln_sub
        pltpu.VMEM((256, W), jnp.bfloat16),  # dy_sub
        pltpu.VMEM((256, 4 * W), jnp.bfloat16),  # qgkv_sub
        pltpu.VMEM((256, W), jnp.bfloat16),  # ag_sub
        pltpu.VMEM((256, W), jnp.bfloat16),  # dog_sub
        pltpu.VMEM((256, 4 * W), jnp.bfloat16),  # dqgkv_sub
        pltpu.VMEM((256, W), jnp.float32),  # dln_sub
        pltpu.VMEM((256, W), jnp.float32),  # dxin_sub
        pltpu.VMEM((256, 256), jnp.bfloat16),  # q_mat
        pltpu.VMEM((256, 256), jnp.bfloat16),  # k_mat
        pltpu.VMEM((256, 256), jnp.bfloat16),  # v_mat
        pltpu.VMEM((256, 256), jnp.bfloat16),  # do_mat
        pltpu.VMEM((256, 256), jnp.float32),  # s_buf
        pltpu.VMEM((256, 256), jnp.float32),  # dv_buf
        pltpu.VMEM((256, 256), jnp.float32),  # pTf_buf
        pltpu.VMEM((256, 256), jnp.bfloat16),  # pT_buf
        pltpu.VMEM((256, 128), jnp.float32),  # qu_buf
        pltpu.VMEM((256, 128), jnp.float32),  # ku_buf
        pltpu.VMEM((64, 128), jnp.float32),  # r_buf
        pltpu.VMEM((32, 128), jnp.float32),  # D_buf
        pltpu.VMEM((n_meta, 256, 128), jnp.float32),  # meta_buf
        pltpu.SemaphoreType.DMA,
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    outs = pl.pallas_call(
        _bwd_kernel,
        out_shape=out_shapes,
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=scratch,
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",), vmem_limit_mib=64, fuse_transposed_lhs=True, interpret=interpret
        ),
        interpret=interpret_arg,
    )(*srcs_pad, dy_pad, lse_log2, q_ar_8w, gpa_8w, w_qgkv, gq_t_128, gk_t_128, b_h_T_log2, w_o)
    return (
        outs[:M],
        outs[M],
        outs[M + 1],
        outs[M + 2],
        outs[M + 3],
        outs[M + 4],
        outs[M + 5],
        outs[M + 6],
    )
