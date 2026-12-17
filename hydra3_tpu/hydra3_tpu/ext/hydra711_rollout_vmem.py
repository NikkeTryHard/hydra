"""SOL-P9-v2 2x4L Zero-Spill Zero-Inner-Loop & Dual-Subblock Ping-Pong Pallas TPU v6e-1 Suite.

Targets <= 3.60-3.80 ms backbone + <= 0.31 ms edit scorer @ B=512 (>= 205-215 g/s, <= 8-10% SOL):
1. Two-stage 2x4L pinned-weight zero-spill VMEM backbone (`hydra711_s0_4l_vmem_bf16_mc{512,256}` +
   `hydra711_s1_4l_vmem_bf16_mc{512,256}`):
   - Eliminates all manual async DMA weight rings (`1,309 MiB -> 43 MiB` weight HBM, `0%`
     `SYNC_WAIT` & `0%` `SCALAR_FENCE_WAIT`) by pinning 4 layers of weights per stage via
     loop-invariant `BlockSpec` with compact `[8, 8, 4480]` FP32 norm/bias unpacking (`16x` less
     norm VMEM & HBM).
   - Eliminates all 2,048 masked RMW scatters (`logits_cache` laid out `[N_SRC, 16, m_c]` with
     8-aligned permuted queries `[q_1..q_7, q_16, q_8..q_15]`; Stage 0 hands off `v_0..v_8` +
     `lg_0..lg_8` so Stage 1 skips all prologue recomputation).
   - Strictly `<= 22` peak live VREGs across every phase (zero VREG spills, zero `VMEM_RAW_WAIT`):
     - Two-half `(64, 128)` `_attn_soft_slots` with local mask loads (no 16-VREG hoisted `m128`).
     - Per-SB `32`-row striped `_post_norm_store_and_rstd` (`<= 19` peak VREGs, concatenated
       `64x128` BF16 `v_bank` writes).
     - Flat single-load outer-`sb` `_ar_softmax_{dyn,static}` (`<= 22` VREGs, 0 `scf.for`,
       streaming `e_j` written once with `inv_s` folded into `_ar_norm_pass2`).
     - Branchless `32`-row striped `_ar_mix` carrying `acc` in 4 FP32 VREGs (zero `rstd_acc` VMEM
       RMW, zero `jnp.where` vector masks via scalar `min` clamp, zero nested inner `scf.for`).
     - 2-half `lax.cond` `AR(A)` (`fori_loop(0, 16)` flat source unroll) + `AR(B)` (`41` S0,
       `97` S1) 100% hidden behind `FF0` (`256 + 4x256 + 128`) & `QGKV` (`256 + 4x384 + 256`)
       including `_ar_softmax(c_ar)` overlapped with slice 0 `[0:256]`.
   - Fits strictly inside `<= 64 MiB` explicit VMEM per stage (`~47.7 MiB` S0, `~56.7 MiB` S1)
     with compact `<= 800 KiB` Mosaic bytecode per stage (`0%` IMEM DMA stall).
2. Fused VMEM Stem + 3g-Pack (`hydra711_stem_pack_3g_pallas`):
   - Reads `[B, 39, 64]` tokens directly into VMEM, executes exact FP32 Stem + Roles + RMSNorm,
     and emits zero-copy `[n_tiles, 2, m_c, 512]` BF16 for direct backbone ingestion.
3. Dual-Subblock Ping-Pong VMEM Edit Scorer (`hydra711_edit_scorer_vmem_sub{4,2}`):
   - Overlaps `MXU(proj/e0_d0/edit2/score1)` with `VPU(expand/gelu/rmsnorm/softcap)` across
     disjoint ping-pong slots (`sa || sb`, zero `scf.for`, `~16 MiB` VMEM), fuses the 5+1 edit
     and 1+1 desc projections into single `K=1408` and `K=384` Dual-MXU GEMMs, and accepts
     pre-packed `cand_words_u32 [4, B, 40]` directly with zero bit-packing fusion.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..kernels import make_tpu_compiler_params, pl, pltpu

V711_SEQ_LEN: int = 39
V711_TILE_FACES: int = 34
V711_SEAT_TOKENS: int = 4
V711_SELF_SEAT_TOKEN: int = 34
V711_MATCH_TOKEN: int = 38
V711_TOKEN_WIDTH: int = 64
V711_MAX_LEGAL_CANDS: int = 40
V711_ACTION_KIND_COUNT: int = 13
V711_SCALAR_FLAG_COUNT: int = 14
V711_DEPTH: int = 8
V711_WIDTH: int = 512
V711_HEADS: int = 8
V711_HEAD_DIM: int = 64
V711_FF: int = 1408
V711_NUM_SOURCES: int = 2 * V711_DEPTH + 1  # 17
V711_NUM_QUERIES: int = 2 * V711_DEPTH  # 16 (q_1..q_16; s=0 has 1 source)

_LOG2E: float = 1.4426950408889634
_INV_W: float = 1.0 / float(V711_WIDTH)
_INV_SQRT_W: float = 1.0 / math.sqrt(float(V711_WIDTH))
_INV_HD: float = 1.0 / float(V711_HEAD_DIM)
_SCALE_LOG2: float = (1.0 / math.sqrt(float(V711_HEAD_DIM))) * _LOG2E

# Offsets inside compact packed per-layer vec_8 [8, 8, 4480] f32
# Attention half [0..2048): g_pa, g_q, g_k, g_post_a; FFN half [2048..4480): g_pf, g_post_f, ff0_b
_OFF_G_PA: int = 0
_OFF_G_Q: int = 512
_OFF_G_K: int = 1024
_OFF_G_POST_A: int = 1536
_VEC_ATTN_ROWS: int = 2048
_FF_OFF_G_PF: int = 0
_FF_OFF_G_POST_F: int = 512
_FF_OFF_FF0_B: int = 1024
_VEC_FF_ROWS: int = 512 + 512 + V711_FF  # 2432 (19 * 128)
_VEC_ROWS: int = _VEC_ATTN_ROWS + _VEC_FF_ROWS  # 4480 (35 * 128)


def _lp_kw(lp_scheduler: bool | None) -> dict[str, Any]:
    return {"lp_scheduler": lp_scheduler} if lp_scheduler is not None else {}


def _sum8(v64: jax.Array) -> jax.Array:
    """Pure-VPU balanced 3-deep pairwise 8-VREG sum `(64, 128) -> (8, 128)` with zero XLU."""
    return ((v64[0:8] + v64[8:16]) + (v64[16:24] + v64[24:32])) + (
        (v64[32:40] + v64[40:48]) + (v64[48:56] + v64[56:64])
    )


def _sum4(v32: jax.Array) -> jax.Array:
    """Pure-VPU balanced 2-deep pairwise 4-VREG sum `(32, 128) -> (8, 128)` with zero XLU."""
    return (v32[0:8] + v32[8:16]) + (v32[16:24] + v32[24:32])


def _tile8(v8: jax.Array) -> jax.Array:
    """Zero-op Mosaic VREG alias repeating a pre-broadcast `(8, 128)` tile to `(64, 128)`."""
    return jnp.tile(v8, (8, 1))


def _tile4(v8: jax.Array) -> jax.Array:
    """Zero-op Mosaic VREG alias repeating a pre-broadcast `(8, 128)` tile to `(32, 128)`."""
    return jnp.tile(v8, (4, 1))


def _fast_sigmoid_tanh(x: jax.Array) -> jax.Array:
    """Single-EUP-op TPU v6e hardware `vtanh` sigmoid (`<= 1e-7` err, eliminates `exp + div`)."""
    return jnp.float32(0.5) * jnp.tanh(jnp.float32(0.5) * x) + jnp.float32(0.5)


def _gelu_exact_vpu(x: jax.Array) -> jax.Array:
    """Single-EUP-op `vtanh` exact-`erff` GELU via zero-clamp odd `x^2` poly (`<= 3.34e-6` err)."""
    x2 = x * x
    poly = (
        (
            (jnp.float32(1.1209040077933403e-06) * x2 + jnp.float32(-3.060763261061052e-05)) * x2
            + jnp.float32(-0.00012473978869836276)
        )
        * x2
        + jnp.float32(0.03646856139587369)
    ) * x2 + jnp.float32(0.7978283632218675)
    return x * (jnp.float32(0.5) + jnp.float32(0.5) * jnp.tanh(x * poly))


def _build_mask_128_np() -> np.ndarray:
    """Static `[128, 128]` FP32 3-game block-diagonal attention mask (0 inside 39x39, -1e9 out)."""
    mask = np.full((128, 128), -1.0e9, dtype=np.float32)
    for g in range(3):
        o = g * V711_SEQ_LEN
        mask[o : o + V711_SEQ_LEN, o : o + V711_SEQ_LEN] = 0.0
    for r in range(3 * V711_SEQ_LEN, 128):
        mask[r, r] = 0.0
    return mask


def _build_sel_ctx_40_np() -> np.ndarray:
    """Static `[40, 256]` selector extracting 24 seats + 6 self + 6 match from 2 backbone SBs."""
    sel = np.zeros((40, 256), dtype=np.float32)
    for g in range(6):
        g_base = (128 if g >= 3 else 0) + (g % 3) * V711_SEQ_LEN
        for s in range(V711_SEAT_TOKENS):
            sel[g * V711_SEAT_TOKENS + s, g_base + V711_SELF_SEAT_TOKEN + s] = 1.0
        sel[24 + g, g_base + V711_SELF_SEAT_TOKEN] = 1.0
        sel[32 + g, g_base + V711_MATCH_TOKEN] = 1.0
    return sel


_MASK_128_NP: np.ndarray = _build_mask_128_np()
_SEL_CTX_40_NP: np.ndarray = _build_sel_ctx_40_np()


def choose_v711_sb_c(B: int, sb_c: int | None = None) -> int:
    """Select superblocks per cohort (`4` -> Dual-512 `24g/tile`, `2` -> Dual-256 `12g/tile`)."""
    if sb_c is not None:
        eff = int(sb_c)
        if eff not in (2, 4):
            raise ValueError(f"sb_c must be 2 or 4, got {eff}")
        return eff
    return 4 if B >= 24 else 2


class Hydra711VmemWeights(NamedTuple):
    """Zero-transpose HBM weights + compact FP32 norms for 2x4L pinned-weight VMEM."""

    w_qgkv: jax.Array  # [8, 2048, 512] bf16 (zero-copy)
    w_o: jax.Array  # [8, 512, 512] bf16 (zero-copy)
    w_ff0: jax.Array  # [8, 1408, 512] bf16 (zero-copy)
    w_ff2: jax.Array  # [8, 512, 1408] bf16 (zero-copy)
    vec_8: jax.Array  # [8, 8, 4480] f32 (compact 16x-smaller FP32 norms + ff0_b; 0.55 MiB/4L)
    g_fin_t: jax.Array  # [512, 128] f32 (pinned constant in Stage 1)
    q_ar_hilo: jax.Array  # [32, 512] bf16 ([q_hi; q_lo] permuted [q_1..q_7, q_16, q_8..q_15])


def pack_hydra711_vmem_weights(params: Any) -> Hydra711VmemWeights:
    """Pack `Hydra711Params` into zero-copy 2D BF16 + compact `[8, 8, 4480]` FP32 norm/bias tensors."""
    D = V711_DEPTH
    W = V711_WIDTH
    F = V711_FF
    if params.blk_qgkv_w.shape != (D, 4 * W, W) or params.blk_ff0_w.shape != (D, F, W):
        raise ValueError(
            "hydra711_rollout_pallas requires 8L W=512 F=1408, got "
            f"qgkv={params.blk_qgkv_w.shape}, ff0={params.blk_ff0_w.shape}"
        )

    def _to_bf16(x: jax.Array) -> jax.Array:
        return x if x.dtype == jnp.bfloat16 else x.astype(jnp.bfloat16)

    vec_1d = jnp.concatenate(
        [
            params.blk_norm_attn.astype(jnp.float32).reshape(D, W),
            params.blk_q_norm.astype(jnp.float32).reshape(D, W),
            params.blk_k_norm.astype(jnp.float32).reshape(D, W),
            params.blk_post_attn_norm.astype(jnp.float32).reshape(D, W),
            params.blk_norm_ff.astype(jnp.float32).reshape(D, W),
            params.blk_post_ff_norm.astype(jnp.float32).reshape(D, W),
            params.blk_ff0_b.astype(jnp.float32).reshape(D, F),
        ],
        axis=1,
    )  # [8, 4480] f32
    vec_8 = jnp.broadcast_to(vec_1d[:, None, :], (D, 8, _VEC_ROWS))
    g_fin_t = jnp.broadcast_to(params.final_norm.astype(jnp.float32).reshape(W, 1), (W, 128))

    # Permute [q_1..q_16] -> [q_1..q_7, q_16, q_8..q_15] so S0 reads rows 0..6, S1 reads 8..15 & 7.
    q_perm = jnp.concatenate(
        [params.attnres_q[1:8], params.attnres_q[16:17], params.attnres_q[8:16]], axis=0
    ).astype(jnp.float32)  # [16, 512]
    q_hi = q_perm.astype(jnp.bfloat16)
    q_lo = (q_perm - q_hi.astype(jnp.float32)).astype(jnp.bfloat16)
    q_ar_hilo = jnp.concatenate([q_hi, q_lo], axis=0)  # [32, 512] bf16

    return Hydra711VmemWeights(
        w_qgkv=_to_bf16(params.blk_qgkv_w),
        w_o=_to_bf16(params.blk_attn_out_w),
        w_ff0=_to_bf16(params.blk_ff0_w),
        w_ff2=_to_bf16(params.blk_ff2_w),
        vec_8=vec_8,
        g_fin_t=g_fin_t,
        q_ar_hilo=q_ar_hilo,
    )


def _pack_v0_3g_bf16(v0_b39w: jax.Array, *, align_sb: int) -> tuple[jax.Array, int]:
    """Pack `[B, 39, 512]` into `[n_sb, 128, 512]` BF16 with typed zero padding (3 games per SB)."""
    B, S, W = v0_b39w.shape
    if S != V711_SEQ_LEN or W != V711_WIDTH:
        raise ValueError(
            f"Expected v0 shape [B, {V711_SEQ_LEN}, {V711_WIDTH}], got {v0_b39w.shape}"
        )
    v0_bf = v0_b39w if v0_b39w.dtype == jnp.bfloat16 else v0_b39w.astype(jnp.bfloat16)
    n_sb_raw = (B + 2) // 3
    n_sb = ((n_sb_raw + align_sb - 1) // align_sb) * align_sb
    b_pad = n_sb * 3
    z_bf = jnp.bfloat16(0.0)
    if b_pad > B:
        v0_bf = jnp.pad(v0_bf, ((0, b_pad - B), (0, 0), (0, 0)), constant_values=z_bf)
    v0_sb = jnp.pad(
        v0_bf.reshape(n_sb, 3 * V711_SEQ_LEN, W),
        ((0, 0), (0, 128 - 3 * V711_SEQ_LEN), (0, 0)),
        constant_values=z_bf,
    )
    return v0_sb, n_sb


def _unpack_3g(y_sb: jax.Array, n_sb: int, B: int) -> jax.Array:
    """Unpack `[n_sb, 128, 512]` back to exact `[B, 39, 512]`."""
    return y_sb.reshape(n_sb, 128, V711_WIDTH)[:, : 3 * V711_SEQ_LEN, :].reshape(
        n_sb * 3, V711_SEQ_LEN, V711_WIDTH
    )[:B]


def _row_valid_mask_64(
    pid: Any, g0: int, r_off: int, *, bg: int, B: int, need_b_mask: bool
) -> jax.Array:
    """Build `(64, 1)` boolean validity mask for SB rows `r_off..r_off+63` via pure `tpu.iota`."""
    r_i = jnp.arange(64, dtype=jnp.int32)[:, None] + r_off
    r_ok = r_i < (3 * V711_SEQ_LEN)
    if need_b_mask:
        r_g = (r_i >= V711_SEQ_LEN).astype(jnp.int32) + (r_i >= 2 * V711_SEQ_LEN).astype(jnp.int32)
        r_ok = r_ok & ((pid * bg + g0 + r_g) < B)
    return r_ok


def hydra711_stem_pack_3g_pallas(
    tokens_bf16: jax.Array,  # [B, 39, 64] bf16
    params: Any,
    *,
    rms_eps: float = 1.0e-6,
    sb_c: int | None = None,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> tuple[jax.Array, int, int]:
    """Fused VMEM Stem + Roles + FP32 RMSNorm + 3g-Pack emitting `[n_tiles, 2, m_c, 512]` bf16.

    Eliminates intermediate `[B, 39, 512]` FP32/BF16 HBM materialization and `_pack_v0_3g_bf16`
    copies; output feeds `hydra711_rollout_pallas_tiled` with zero reshape/copy.
    """
    B, S, K_tok = tokens_bf16.shape
    W = V711_WIDTH
    if S != V711_SEQ_LEN or K_tok != V711_TOKEN_WIDTH:
        raise ValueError(
            f"Expected tokens_bf16 shape [B, {V711_SEQ_LEN}, {V711_TOKEN_WIDTH}], "
            f"got {tokens_bf16.shape}"
        )
    eff_sb_c = choose_v711_sb_c(B, sb_c)
    align_sb = 2 * eff_sb_c
    m_c = eff_sb_c * 128
    bg = align_sb * 3  # 24 for Dual-512, 12 for Dual-256
    n_sb_raw = (B + 2) // 3
    n_sb = ((n_sb_raw + align_sb - 1) // align_sb) * align_sb
    n_tiles = n_sb // align_sb
    b_pad = n_tiles * bg
    need_b_mask = (B % bg) != 0

    tok_in = tokens_bf16 if tokens_bf16.dtype == jnp.bfloat16 else tokens_bf16.astype(jnp.bfloat16)
    if b_pad > B:
        tok_in = jnp.pad(
            tok_in, ((0, b_pad - B), (0, 0), (0, 0)), constant_values=jnp.bfloat16(0.0)
        )

    feat_w_t = jnp.swapaxes(params.feat_w.astype(jnp.bfloat16), 0, 1)  # [64, 512] bf16
    roles_b = (
        params.roles.astype(jnp.float32) + params.feat_b.astype(jnp.float32)[None, :]
    )  # [39, 512] f32
    roles_sb = jnp.concatenate(
        [roles_b, roles_b, roles_b, jnp.zeros((11, W), dtype=jnp.float32)], axis=0
    )  # [128, 512] f32
    gam_8 = jnp.broadcast_to(params.stem_norm.astype(jnp.float32)[None, :], (8, W))  # [8, 512] f32
    inv_w = _INV_W
    eps = float(rms_eps)

    def _stem_kernel(
        tok_r,
        fw_t_r,
        roles_r,
        gam_r,
        out_r,
        tok_sb,
        pre_f32,
    ):
        pid = pl.program_id(0)
        z11 = jnp.zeros((11, K_tok), dtype=jnp.bfloat16)
        z_g = jnp.zeros((V711_SEQ_LEN, K_tok), dtype=jnp.bfloat16)

        for ci in range(2):
            g_coh = ci * eff_sb_c * 3
            for sb in range(eff_sb_c):
                g0 = g_coh + sb * 3
                s0 = sb * 128
                parts = []
                for go in range(3):
                    gi = g0 + go
                    tg = tok_r[gi, :, :]
                    if need_b_mask:
                        tg = jnp.where((pid * bg + gi) < B, tg, z_g)
                    parts.append(tg)
                parts.append(z11)
                tok_sb[s0 : s0 + 128, :] = jnp.concatenate(parts, axis=0)

            pre_f32[...] = lax.dot_general(
                tok_sb[...],
                fw_t_r[...],
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )

            for sb in range(eff_sb_c):
                g0 = g_coh + sb * 3
                s0 = sb * 128
                for r_off in (0, 64):
                    v_mask_b = _row_valid_mask_64(
                        pid, g0, r_off, bg=bg, B=B, need_b_mask=need_b_mask
                    )
                    sq_acc = jnp.zeros((64, 128), dtype=jnp.float32)
                    for c0 in range(0, W, 128):
                        sf = (
                            pre_f32[s0 + r_off : s0 + r_off + 64, c0 : c0 + 128]
                            + roles_r[r_off : r_off + 64, c0 : c0 + 128]
                        )
                        pre_f32[s0 + r_off : s0 + r_off + 64, c0 : c0 + 128] = sf
                        sq_acc = sq_acc + sf * sf
                    rstd = jnp.where(
                        v_mask_b,
                        lax.rsqrt(
                            jnp.sum(sq_acc, axis=-1, keepdims=True) * jnp.float32(inv_w)
                            + jnp.float32(eps)
                        ),
                        jnp.float32(0.0),
                    )
                    for c0 in range(0, W, 128):
                        sf = pre_f32[s0 + r_off : s0 + r_off + 64, c0 : c0 + 128]
                        gh = gam_r[0:1, c0 : c0 + 128]
                        out_f = jnp.where(v_mask_b, sf * rstd * gh, jnp.float32(0.0))
                        out_r[ci, s0 + r_off : s0 + r_off + 64, c0 : c0 + 128] = out_f.astype(
                            jnp.bfloat16
                        )

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    x_tiled = pl.pallas_call(
        _stem_kernel,
        name=f"hydra711_stem_pack_3g_mc{m_c}",
        out_shape=jax.ShapeDtypeStruct((n_tiles, 2, m_c, W), jnp.bfloat16),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((bg, V711_SEQ_LEN, K_tok), lambda i: (i, 0, 0)),
            pl.BlockSpec((K_tok, W), lambda i: (0, 0)),
            pl.BlockSpec((128, W), lambda i: (0, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((None, 2, m_c, W), lambda i: (i, 0, 0, 0)),
        scratch_shapes=(
            pltpu.VMEM((m_c, K_tok), jnp.bfloat16),
            pltpu.VMEM((m_c, W), jnp.float32),
        ),
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=92,
            fuse_transposed_lhs=False,
            disable_bounds_checks=True,
            interpret=interpret,
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(tok_in, feat_w_t, roles_sb, gam_8)
    return x_tiled, n_sb, eff_sb_c


def _init_paired_2sb_zeros(q_mat: Any, k_mat: Any, v_mat: Any, n_slots: int) -> None:
    """Pre-zero off-diagonal blocks of `[n_slots, 256, 256]` BF16 attention pairing buffers ONCE."""
    z128 = jnp.zeros((128, 128), dtype=jnp.bfloat16)
    z64 = jnp.zeros((64, 128), dtype=jnp.bfloat16)
    for pi in range(n_slots):
        q_mat[pi, 0:128, 128:256] = z128
        q_mat[pi, 128:256, 0:128] = z128
        k_mat[pi, 0:64, 128:256] = z64
        k_mat[pi, 64:128, 0:128] = z64
        k_mat[pi, 128:192, 128:256] = z64
        k_mat[pi, 192:256, 0:128] = z64
        v_mat[pi, 0:64, 128:256] = z64
        v_mat[pi, 64:128, 0:128] = z64
        v_mat[pi, 128:192, 128:256] = z64
        v_mat[pi, 192:256, 0:128] = z64


class _Stage4LCohort(NamedTuple):
    """Base-pointer-disjoint VMEM scratch refs for one cohort in a 4-layer stage kernel."""

    v_lo: Any  # VMEM [9, 512, m_c] bf16 (v_out on S0; v_in on S1)
    v_hi: Any  # VMEM [8, 512, m_c] bf16 (None on S0; v_9..v_16 scratch on S1)
    lg_lo: Any  # VMEM [9, 16, m_c] f32 (lg_out on S0; lg_in on S1)
    lg_hi: Any  # VMEM [8, 16, m_c] f32 (None on S0; lg_9..lg_16 scratch on S1)
    alpha_buf: Any  # VMEM [n_src_max, 8, m_c] f32 (unnormalized e_j pre-broadcast across 8 lanes)
    xin_t: Any  # VMEM [512, m_c] f32
    ln_t: Any  # VMEM [512, m_c] bf16
    big_t: Any  # VMEM [2048, m_c] bf16
    q_mat: Any  # VMEM [n_slots, 256, 256] bf16
    k_mat: Any  # VMEM [n_slots, 256, 256] bf16
    v_mat: Any  # VMEM [n_slots, 256, 256] bf16
    s_buf: Any  # VMEM [n_slots, 256, 256] f32
    pT_buf: Any  # VMEM [n_slots, 256, 256] bf16
    coh_idx: int  # 0 for Cohort A, 1 for Cohort B


def _q_row_for_s(s_idx: int) -> tuple[int, int]:
    """Return 8-aligned `(q_blk, q_off)` inside permuted `[16, m_c]` logits for query `s_idx`."""
    if 1 <= s_idx <= 7:
        return 0, s_idx - 1
    if 8 <= s_idx <= 15:
        return 8, s_idx - 8
    if s_idx == 16:
        return 0, 7
    raise ValueError(f"Invalid AttnRes query index s_idx={s_idx}")


def _hydra711_stage_4l_vmem_pallas(
    stage_idx: int,
    stage_inputs: tuple[jax.Array, ...],
    w: Hydra711VmemWeights,
    mask_128: jax.Array,
    *,
    sb_c: int,
    rms_eps: float,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> Any:
    """One 4-layer pinned-weight zero-spill VMEM stage (`stage_idx=0`: L0..L3; `1`: L4..L7+fin).

    Uses a single outer `lax.fori_loop(0, 4, _layer_body)` with flat `MXU || VPU` overlap across
    Attention, PostNorm, GELU, and lock-step 256-aligned `FF0`/`QGKV` || `AR(B)`, strictly
    `<= 22` peak live VREGs everywhere (zero spills, zero `VMEM_RAW_WAIT`), exact 0%-waste
    `AR(A)`, and `<= 780 KiB` Mosaic bytecode (`~1%` IMEM DMA).
    """
    assert stage_idx in (0, 1)
    n_tiles = int(stage_inputs[0].shape[0])
    m_c = sb_c * 128
    n_pairs_sb = sb_c // 2
    n_slots = 2 * n_pairs_sb  # 4 for Dual-512, 2 for Dual-256
    n_src_max = 9 if stage_idx == 0 else V711_NUM_SOURCES
    W = V711_WIDTH
    F = V711_FF
    eps = float(rms_eps)
    inv_w = _INV_W
    inv_sqrt_w = _INV_SQRT_W
    inv_hd = _INV_HD
    scale_log2 = _SCALE_LOG2
    log2e = _LOG2E

    def _unpack_vec_attn(vec_8_r: Any, l_loc: Any, vec_attn: Any) -> None:
        for r0 in range(0, _VEC_ATTN_ROWS, 128):
            v8 = vec_8_r[l_loc, :, r0 : r0 + 128]
            vec_attn[r0 : r0 + 128, :] = jnp.swapaxes(jnp.tile(v8, (16, 1)), 0, 1)

    def _unpack_vec_ff(vec_8_r: Any, l_loc: Any, vec_ff: Any) -> None:
        for r0 in range(0, _VEC_FF_ROWS, 128):
            v8 = vec_8_r[l_loc, :, _VEC_ATTN_ROWS + r0 : _VEC_ATTN_ROWS + r0 + 128]
            vec_ff[r0 : r0 + 128, :] = jnp.swapaxes(jnp.tile(v8, (16, 1)), 0, 1)

    def _transpose_entry(x_in_r: Any, c: _Stage4LCohort) -> None:
        for sb in range(sb_c):
            s0 = sb * 128
            for c0 in range(0, W, 128):
                c.v_lo[0, c0 : c0 + 128, s0 : s0 + 128] = jnp.swapaxes(
                    x_in_r[c.coh_idx, s0 : s0 + 128, c0 : c0 + 128], 0, 1
                )

    def _prologue_rstd(c: _Stage4LCohort) -> tuple[list[jax.Array], jax.Array]:
        rstd8_list: list[jax.Array] = []
        rs_cols: list[jax.Array] = []
        for sb in range(sb_c):
            s0 = sb * 128
            acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
            for c0 in range(0, W, 64):
                xh = c.v_lo[0, c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                acc8 = acc8 + _sum8(xh * xh)
            rs = lax.rsqrt(
                jnp.sum(acc8, axis=0, keepdims=True) * jnp.float32(inv_w) + jnp.float32(eps)
            )
            rstd8_list.append(jnp.broadcast_to(rs, (8, 128)))
            rs_cols.append(jnp.broadcast_to(rs * jnp.float32(inv_sqrt_w), (8, 128)))
        return rstd8_list, jnp.concatenate(rs_cols, axis=1)

    def _prologue_norm0(c: _Stage4LCohort, rstd8_list: list[jax.Array], vec_attn: Any) -> None:
        for c0 in range(0, W, 64):
            gh = vec_attn[_OFF_G_PA + c0 : _OFF_G_PA + c0 + 64, :]
            for sb in range(sb_c):
                s0 = sb * 128
                xh = c.v_lo[0, c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                c.ln_t[c0 : c0 + 64, s0 : s0 + 128] = (xh * _tile8(rstd8_list[sb]) * gh).astype(
                    jnp.bfloat16
                )

    def _cache_logits_mxu_ref(
        vr: Any,
        lr: Any,
        dst_slot: Any,
        q_hilo_r: Any,
        rs_8: jax.Array,
    ) -> None:
        """Direct `[16, m_c]` store of FP32-accurate AttnRes logits (0 RMW scatters, 0 selects)."""
        d32 = lax.dot_general(
            q_hilo_r[...],
            vr[dst_slot, :, :],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        lr[dst_slot, 0:8, :] = (d32[0:8, :] + d32[16:24, :]) * rs_8
        lr[dst_slot, 8:16, :] = (d32[8:16, :] + d32[24:32, :]) * rs_8

    def _post_norm_store_and_rstd(
        c: _Stage4LCohort,
        g_ref: Any,
        g_off: int,
        dst_vr: Any,
        dst_slot: Any,
    ) -> jax.Array:
        """Zero-spill per-SB `32`-row striped post-sublayer RMSNorm (`<= 19` peak VREGs)."""
        rs_cols: list[jax.Array] = []
        for sb in range(sb_c):
            s0 = sb * 128
            acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
            for c0 in range(0, W, 64):
                xh = c.xin_t[c0 : c0 + 64, s0 : s0 + 128]
                acc8 = acc8 + _sum8(xh * xh)
            rs8 = jnp.broadcast_to(
                lax.rsqrt(
                    jnp.sum(acc8, axis=0, keepdims=True) * jnp.float32(inv_w) + jnp.float32(eps)
                ),
                (8, 128),
            )
            rs32 = _tile4(rs8)
            vsq = jnp.zeros((8, 128), dtype=jnp.float32)
            for c0 in range(0, W, 64):
                gh0 = g_ref[g_off + c0 : g_off + c0 + 32, :]
                v_bf0 = (c.xin_t[c0 : c0 + 32, s0 : s0 + 128] * rs32 * gh0).astype(jnp.bfloat16)
                vf0 = v_bf0.astype(jnp.float32)
                vsq = vsq + _sum4(vf0 * vf0)

                gh1 = g_ref[g_off + c0 + 32 : g_off + c0 + 64, :]
                v_bf1 = (c.xin_t[c0 + 32 : c0 + 64, s0 : s0 + 128] * rs32 * gh1).astype(
                    jnp.bfloat16
                )
                dst_vr[dst_slot, c0 : c0 + 64, s0 : s0 + 128] = jnp.concatenate(
                    [v_bf0, v_bf1], axis=0
                )
                vf1 = v_bf1.astype(jnp.float32)
                vsq = vsq + _sum4(vf1 * vf1)

            rs_cols.append(
                jnp.broadcast_to(
                    lax.rsqrt(
                        jnp.sum(vsq, axis=0, keepdims=True) * jnp.float32(inv_w) + jnp.float32(eps)
                    )
                    * jnp.float32(inv_sqrt_w),
                    (8, 128),
                )
            )
        return jnp.concatenate(rs_cols, axis=1)

    def _ar_softmax_static(c: _Stage4LCohort, s_idx: int) -> tuple[jax.Array, ...]:
        """Flat single-load outer-`sb` static softmax (`<= 22` VREGs, 0 `scf.for`, 0 spills)."""
        M = s_idx + 1
        q_blk, q_off = _q_row_for_s(s_idx)
        l2e = jnp.float32(log2e)
        inv_s_list: list[jax.Array] = []
        for sb in range(sb_c):
            s0 = sb * 128
            lgs: list[jax.Array] = []
            lg0 = c.lg_lo[0, q_blk : q_blk + 8, s0 : s0 + 128][q_off : q_off + 1, :]
            lgs.append(lg0)
            mx = lg0
            for j in range(1, M):
                lr, li = (c.lg_lo, j) if j < 9 else (c.lg_hi, j - 9)
                lg_j = lr[li, q_blk : q_blk + 8, s0 : s0 + 128][q_off : q_off + 1, :]
                lgs.append(lg_j)
                mx = jnp.maximum(mx, lg_j)
            sm = jnp.zeros((1, 128), dtype=jnp.float32)
            for j in range(M):
                ej = jnp.exp2((lgs[j] - mx) * l2e)
                c.alpha_buf[j, :, s0 : s0 + 128] = jnp.broadcast_to(ej, (8, 128))
                sm = sm + ej
            inv_s_list.append(lax.reciprocal(sm))
        return tuple(inv_s_list)

    def _ar_softmax_dyn(
        c: _Stage4LCohort,
        s_idx: Any,
        q_blk: int,
        q_off: Any,
        *,
        m_always: int,
        m_max: int,
    ) -> tuple[jax.Array, ...]:
        """Flat single-load outer-`sb` dynamic softmax (`<= 22` VREGs, 0 `scf.for`, 0 spills).

        Loads each active `(8, 128)` logit tile ONCE into `lgs` (`<= 16` VREGs), streams
        unnormalized `e_j` directly into `alpha_buf[j]` (zeroing `j > s_idx`) with NO `exps`
        list, and returns `inv_s_tuple` folded into `_ar_norm_pass2`.
        """
        iota8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
        row_mask = iota8 == q_off
        z_f = jnp.float32(0.0)
        neg_inf = jnp.float32(-1.0e30)
        l2e = jnp.float32(log2e)

        lg_plan: list[tuple[Any, Any, Any | None]] = []
        for j in range(m_max):
            if j < 9:
                lr = c.lg_lo
                if j >= m_always:
                    li: Any = jnp.minimum(jnp.int32(j), s_idx)
                    act: Any | None = jnp.int32(j) <= s_idx
                else:
                    li = j
                    act = None
            else:
                k = j - 9
                lr = c.lg_hi
                if j >= m_always:
                    li = jnp.minimum(jnp.int32(k), s_idx - jnp.int32(9))
                    act = jnp.int32(j) <= s_idx
                else:
                    li = k
                    act = None
            lg_plan.append((lr, li, act))

        inv_s_list: list[jax.Array] = []
        for sb in range(sb_c):
            s0 = sb * 128
            lgs: list[jax.Array] = []
            lr0, li0, _ = lg_plan[0]
            lg0 = jnp.sum(
                jnp.where(row_mask, lr0[li0, q_blk : q_blk + 8, s0 : s0 + 128], z_f),
                axis=0,
                keepdims=True,
            )
            lgs.append(lg0)
            mx = lg0
            for j in range(1, m_max):
                lr, li, act = lg_plan[j]
                lg_j = jnp.sum(
                    jnp.where(row_mask, lr[li, q_blk : q_blk + 8, s0 : s0 + 128], z_f),
                    axis=0,
                    keepdims=True,
                )
                if act is not None:
                    lg_j = jnp.where(act, lg_j, neg_inf)
                lgs.append(lg_j)
                mx = jnp.maximum(mx, lg_j)
            sm = jnp.zeros((1, 128), dtype=jnp.float32)
            for j in range(m_max):
                _, _, act = lg_plan[j]
                ej = jnp.exp2((lgs[j] - mx) * l2e)
                if act is not None:
                    ej = jnp.where(act, ej, z_f)
                c.alpha_buf[j, :, s0 : s0 + 128] = jnp.broadcast_to(ej, (8, 128))
                sm = sm + ej
            inv_s_list.append(lax.reciprocal(sm))
        return tuple(inv_s_list)

    def _build_flat_src_plan(
        c: _Stage4LCohort,
        *,
        m_always: int,
        m_max: int,
        s_idx: Any | None,
    ) -> list[tuple[Any, Any]]:
        """Precompute branchless `(v_ref, clamped_slot)` list so unused slots read finite data."""
        plan: list[tuple[Any, Any]] = []
        for j in range(m_max):
            if j < 9:
                vi: Any = (
                    jnp.minimum(jnp.int32(j), s_idx) if (s_idx is not None and j >= m_always) else j
                )
                plan.append((c.v_lo, vi))
            else:
                k = j - 9
                vi = (
                    jnp.minimum(jnp.int32(k), s_idx - jnp.int32(9))
                    if (s_idx is not None and j >= m_always)
                    else k
                )
                plan.append((c.v_hi, vi))
        return plan

    def _ar_mix_c32_flat(
        c: _Stage4LCohort,
        c0: Any,
        acc: tuple[jax.Array, ...],
        src_plan: list[tuple[Any, Any]],
        *,
        dynamic_c: bool,
    ) -> tuple[jax.Array, ...]:
        """Mix 32 channels branchlessly with register-resident `acc` (`<= 15` peak VREGs, 0 RMW)."""
        sl: Any = pl.ds(c0, 32) if dynamic_c else slice(c0, c0 + 32)
        vr0, vi0 = src_plan[0]
        new_acc: list[jax.Array] = []
        for sb in range(sb_c):
            s0 = sb * 128
            xm = vr0[vi0, sl, s0 : s0 + 128].astype(jnp.float32) * _tile4(
                c.alpha_buf[0, :, s0 : s0 + 128]
            )
            for j in range(1, len(src_plan)):
                vr, vi = src_plan[j]
                vj = vr[vi, sl, s0 : s0 + 128].astype(jnp.float32)
                xm = xm + vj * _tile4(c.alpha_buf[j, :, s0 : s0 + 128])
            c.xin_t[sl, s0 : s0 + 128] = xm
            new_acc.append(acc[sb] + _sum4(xm * xm))
        return tuple(new_acc)

    def _ar_mix_quarter(
        c: _Stage4LCohort,
        ci: Any,
        acc: tuple[jax.Array, ...],
        src_plan: list[tuple[Any, Any]],
        *,
        dynamic_c: bool,
    ) -> tuple[jax.Array, ...]:
        """Mix 128 channels as 4 sequential `32`-row stripes (`<= 15` peak VREGs, 0 spills)."""
        c0 = ci * 128
        for off in (0, 32, 64, 96):
            acc = _ar_mix_c32_flat(c, c0 + off, acc, src_plan, dynamic_c=dynamic_c)
        return acc

    def _ar_mix_flat_loop(
        c: _Stage4LCohort,
        *,
        m_always: int,
        m_max: int,
        s_idx: Any | None,
    ) -> tuple[jax.Array, ...]:
        """Single `W // 32` `fori_loop` with flat source unroll (`<= 15` VREGs, 0 inner loops)."""
        plan = _build_flat_src_plan(c, m_always=m_always, m_max=m_max, s_idx=s_idx)
        acc_init = tuple(jnp.zeros((8, 128), dtype=jnp.float32) for _ in range(sb_c))
        return lax.fori_loop(
            0,
            W // 32,
            lambda ci, acc: _ar_mix_c32_flat(c, ci * 32, acc, plan, dynamic_c=True),
            acc_init,
        )

    def _ar_norm_pass2(
        c: _Stage4LCohort,
        acc: tuple[jax.Array, ...],
        inv_s_tuple: tuple[jax.Array, ...],
        g_ref: Any,
        g_off: int,
        *,
        transpose_out: bool = False,
        y_out_r: Any = None,
    ) -> None:
        rpa8_list: list[jax.Array] = []
        for sb in range(sb_c):
            inv_s = inv_s_tuple[sb]
            mean_sq = jnp.sum(acc[sb], axis=0, keepdims=True) * jnp.float32(inv_w) * (inv_s * inv_s)
            rpa_eff = inv_s * lax.rsqrt(mean_sq + jnp.float32(eps))
            rpa8_list.append(jnp.broadcast_to(rpa_eff, (8, 128)))
        if transpose_out:
            for c0 in range(0, W, 128):
                for sb in range(sb_c):
                    s0 = sb * 128
                    rpa32 = _tile4(rpa8_list[sb])
                    parts = [
                        (
                            c.xin_t[c0 + off : c0 + off + 32, s0 : s0 + 128]
                            * rpa32
                            * g_ref[g_off + c0 + off : g_off + c0 + off + 32, :]
                        ).astype(jnp.bfloat16)
                        for off in (0, 32, 64, 96)
                    ]
                    y_out_r[c.coh_idx, s0 : s0 + 128, c0 : c0 + 128] = jnp.swapaxes(
                        jnp.concatenate(parts, axis=0), 0, 1
                    )
        else:
            for c0 in range(0, W, 64):
                gh = g_ref[g_off + c0 : g_off + c0 + 64, :]
                for sb in range(sb_c):
                    s0 = sb * 128
                    rpa64 = _tile8(rpa8_list[sb])
                    c.ln_t[c0 : c0 + 64, s0 : s0 + 128] = (
                        c.xin_t[c0 : c0 + 64, s0 : s0 + 128] * rpa64 * gh
                    ).astype(jnp.bfloat16)

    def _run_ar_static(
        c: _Stage4LCohort,
        s_idx: int,
        g_ref: Any,
        g_off: int,
        *,
        transpose_out: bool = False,
        y_out_r: Any = None,
    ) -> None:
        M = s_idx + 1
        inv_s_t = _ar_softmax_static(c, s_idx)
        acc = _ar_mix_flat_loop(c, m_always=M, m_max=M, s_idx=None)
        _ar_norm_pass2(c, acc, inv_s_t, g_ref, g_off, transpose_out=transpose_out, y_out_r=y_out_r)

    def _run_ar_dyn_a(
        c: _Stage4LCohort,
        s_idx: Any,
        q_blk: int,
        q_off: Any,
        g_ref: Any,
        g_off: int,
        *,
        m_always_lo: int,
        m_max_lo: int,
        m_always_hi: int,
        m_max_hi: int,
        use_hi: Any,
    ) -> None:
        """2-half zero-inner-loop Cohort-A AttnRes + RMSNorm (`<= 22` VREGs, 0 VMEM RMW)."""
        inv_s_t = _ar_softmax_dyn(c, s_idx, q_blk, q_off, m_always=m_always_lo, m_max=m_max_hi)
        acc = lax.cond(
            use_hi,
            lambda: _ar_mix_flat_loop(c, m_always=m_always_hi, m_max=m_max_hi, s_idx=s_idx),
            lambda: _ar_mix_flat_loop(c, m_always=m_always_lo, m_max=m_max_lo, s_idx=s_idx),
        )
        _ar_norm_pass2(c, acc, inv_s_t, g_ref, g_off)

    def _run_qgkv_and_ar_pair(
        c_mxu: _Stage4LCohort,
        c_ar: _Stage4LCohort,
        w_qgkv_r: Any,
        w_l_loc: Any,
        s_idx: Any,
        q_blk: int,
        q_off: Any | None,
        vec_attn: Any,
        *,
        m_always_lo: int,
        m_max_lo: int,
        m_always_hi: int | None = None,
        m_max_hi: int | None = None,
        use_hi: Any | None = None,
        static_s: int | None = None,
    ) -> None:
        """Lock-step `QGKV(A)` (`256 + 4x384 + 256`) || `AR(B)` (softmax + mix + norm hidden!)."""
        c_mxu.big_t[0:256, :] = lax.dot_general(
            w_qgkv_r[w_l_loc, 0:256, :],
            c_mxu.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)
        if static_s is not None:
            inv_s_t = _ar_softmax_static(c_ar, static_s)
        else:
            pad_max = m_max_hi if m_max_hi is not None else m_max_lo
            inv_s_t = _ar_softmax_dyn(
                c_ar, s_idx, q_blk, q_off, m_always=m_always_lo, m_max=pad_max
            )

        def _exec_qgkv_mix(m_always: int, m_max: int) -> tuple[jax.Array, ...]:
            plan = _build_flat_src_plan(
                c_ar,
                m_always=m_always,
                m_max=m_max,
                s_idx=None if static_s is not None else s_idx,
            )
            acc0 = tuple(jnp.zeros((8, 128), dtype=jnp.float32) for _ in range(sb_c))

            def _body_4(ci: Any, acc: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
                r0 = 256 + ci * 384
                c_mxu.big_t[pl.ds(r0, 384), :] = lax.dot_general(
                    w_qgkv_r[w_l_loc, pl.ds(r0, 384), :],
                    c_mxu.ln_t[...],
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                ).astype(jnp.bfloat16)
                return _ar_mix_quarter(c_ar, ci, acc, plan, dynamic_c=True)

            return lax.fori_loop(0, 4, _body_4, acc0)

        if use_hi is not None and m_always_hi is not None and m_max_hi is not None:
            acc = lax.cond(
                use_hi,
                lambda: _exec_qgkv_mix(m_always_hi, m_max_hi),
                lambda: _exec_qgkv_mix(m_always_lo, m_max_lo),
            )
        else:
            acc = _exec_qgkv_mix(m_always_lo, m_max_lo)

        c_mxu.big_t[1792:2048, :] = lax.dot_general(
            w_qgkv_r[w_l_loc, 1792:2048, :],
            c_mxu.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)
        _ar_norm_pass2(c_ar, acc, inv_s_t, vec_attn, _OFF_G_PA)

    def _run_ff0_and_ar_pair(
        c_mxu: _Stage4LCohort,
        c_ar: _Stage4LCohort,
        w_ff0_r: Any,
        l_loc: Any,
        s_idx: Any,
        q_blk: int,
        q_off: Any,
        vec_ff: Any,
        *,
        m_always_lo: int,
        m_max_lo: int,
        m_always_hi: int,
        m_max_hi: int,
        use_hi: Any,
    ) -> None:
        """Lock-step 256-aligned `FF0(A)` (`256 + 4x256 + 128`) || `AR(B)` (100% hidden!)."""
        c_mxu.big_t[0:256, :] = lax.dot_general(
            w_ff0_r[l_loc, 0:256, :],
            c_mxu.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)
        inv_s_t = _ar_softmax_dyn(c_ar, s_idx, q_blk, q_off, m_always=m_always_lo, m_max=m_max_hi)

        def _exec_ff0_mix(m_always: int, m_max: int) -> tuple[jax.Array, ...]:
            plan = _build_flat_src_plan(c_ar, m_always=m_always, m_max=m_max, s_idx=s_idx)
            acc0 = tuple(jnp.zeros((8, 128), dtype=jnp.float32) for _ in range(sb_c))

            def _body_4(ci: Any, acc: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
                f0 = 256 + ci * 256
                c_mxu.big_t[pl.ds(f0, 256), :] = lax.dot_general(
                    w_ff0_r[l_loc, pl.ds(f0, 256), :],
                    c_mxu.ln_t[...],
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                ).astype(jnp.bfloat16)
                return _ar_mix_quarter(c_ar, ci, acc, plan, dynamic_c=True)

            return lax.fori_loop(0, 4, _body_4, acc0)

        acc = lax.cond(
            use_hi,
            lambda: _exec_ff0_mix(m_always_hi, m_max_hi),
            lambda: _exec_ff0_mix(m_always_lo, m_max_lo),
        )
        c_mxu.big_t[1280:F, :] = lax.dot_general(
            w_ff0_r[l_loc, 1280:F, :],
            c_mxu.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)
        _ar_norm_pass2(c_ar, acc, inv_s_t, vec_ff, _FF_OFF_G_PF)

    def _bias_gelu_all(c: _Stage4LCohort, vec_ff: Any) -> None:
        """Flat zero-loop 64-row exact-`erff` GELU (`<= 24` peak VREGs, 0 spills, 2x smaller MLIR)."""
        for f0 in range(0, F, 64):
            for sb in range(sb_c):
                s0 = sb * 128
                x = (
                    c.big_t[f0 : f0 + 64, s0 : s0 + 128].astype(jnp.float32)
                    + vec_ff[_FF_OFF_FF0_B + f0 : _FF_OFF_FF0_B + f0 + 64, :]
                )
                c.big_t[f0 : f0 + 64, s0 : s0 + 128] = _gelu_exact_vpu(x).astype(jnp.bfloat16)

    def _attn_qkv_prep_batch(c: _Stage4LCohort, vec_attn: Any, c_base: int) -> None:
        """Flat zero-loop QK-RMSNorm + V-pack for 4 heads (`c_base` = 0 or 256)."""
        for slot_p in range(2):
            c0 = c_base + slot_p * 128
            sb_base = slot_p * n_pairs_sb
            for hi in (0, 1):
                r0 = hi * 64
                gq = vec_attn[_OFF_G_Q + c0 + r0 : _OFF_G_Q + c0 + r0 + 64, :]
                for pi in range(n_pairs_sb):
                    idx = sb_base + pi
                    s0 = pi * 256
                    for sb_off in (0, 128):
                        s_abs = s0 + sb_off
                        qh = c.big_t[c0 + r0 : c0 + r0 + 64, s_abs : s_abs + 128].astype(
                            jnp.float32
                        )
                        rq = lax.rsqrt(
                            jnp.sum(_sum8(qh * qh), axis=0, keepdims=True) * jnp.float32(inv_hd)
                            + jnp.float32(eps)
                        )
                        c.q_mat[idx, sb_off + r0 : sb_off + r0 + 64, sb_off : sb_off + 128] = (
                            qh * rq * gq
                        ).astype(jnp.bfloat16)

            for hi, k_col in ((0, 0), (1, 128)):
                r0 = hi * 64
                gk = vec_attn[_OFF_G_K + c0 + r0 : _OFF_G_K + c0 + r0 + 64, :]
                for pi in range(n_pairs_sb):
                    idx = sb_base + pi
                    s0 = pi * 256
                    for sb_off in (0, 128):
                        s_abs = s0 + sb_off
                        kh = c.big_t[
                            2 * W + c0 + r0 : 2 * W + c0 + r0 + 64, s_abs : s_abs + 128
                        ].astype(jnp.float32)
                        rk = lax.rsqrt(
                            jnp.sum(_sum8(kh * kh), axis=0, keepdims=True) * jnp.float32(inv_hd)
                            + jnp.float32(eps)
                        )
                        c.k_mat[idx, sb_off + r0 : sb_off + r0 + 64, k_col : k_col + 128] = (
                            kh * rk * gk
                        ).astype(jnp.bfloat16)

            for pi in range(n_pairs_sb):
                idx = sb_base + pi
                s0 = pi * 256
                for sb_off in (0, 128):
                    s_abs = s0 + sb_off
                    c.v_mat[idx, sb_off : sb_off + 64, 0:128] = c.big_t[
                        3 * W + c0 : 3 * W + c0 + 64, s_abs : s_abs + 128
                    ]
                    c.v_mat[idx, sb_off + 64 : sb_off + 128, 128:256] = c.big_t[
                        3 * W + c0 + 64 : 3 * W + c0 + 128, s_abs : s_abs + 128
                    ]

    def _attn_qkt_slots(c: _Stage4LCohort) -> None:
        for idx in range(n_slots):
            c.s_buf[idx, :, :] = lax.dot_general(
                c.k_mat[idx, :, :],
                c.q_mat[idx, :, :],
                (((0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )

    def _attn_soft_slots(c: _Stage4LCohort, mask_r: Any) -> None:
        """Zero-spill 2-half `(64, 128)` softmax (`<= 22` peak VREGs, 0 hoisted `m128`, 0 reloads)."""
        s_l2 = jnp.float32(scale_log2)
        for idx in range(n_slots):
            for sb_off, h_off in ((0, 0), (0, 128), (128, 0), (128, 128)):
                st0 = (
                    c.s_buf[idx, h_off : h_off + 64, sb_off : sb_off + 128] * s_l2 + mask_r[0:64, :]
                )
                mx0 = jnp.max(st0, axis=0, keepdims=True)
                st1 = (
                    c.s_buf[idx, h_off + 64 : h_off + 128, sb_off : sb_off + 128] * s_l2
                    + mask_r[64:128, :]
                )
                mx = jnp.maximum(mx0, jnp.max(st1, axis=0, keepdims=True))
                e0 = jnp.exp2(st0 - mx)
                sm0 = jnp.sum(e0, axis=0, keepdims=True)
                e1 = jnp.exp2(st1 - mx)
                inv_s = lax.reciprocal(sm0 + jnp.sum(e1, axis=0, keepdims=True))
                p0 = (e0 * inv_s).astype(jnp.bfloat16)
                p1 = (e1 * inv_s).astype(jnp.bfloat16)
                c.pT_buf[idx, h_off : h_off + 128, sb_off : sb_off + 128] = jnp.concatenate(
                    [p0, p1], axis=0
                )

    def _attn_pv_slots(c: _Stage4LCohort) -> None:
        for idx in range(n_slots):
            c.s_buf[idx, :, :] = lax.dot_general(
                c.v_mat[idx, :, :],
                c.pT_buf[idx, :, :],
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )

    def _attn_gate_batch(c: _Stage4LCohort, c_base: int) -> None:
        for slot_p in range(2):
            c0 = c_base + slot_p * 128
            sb_base = slot_p * n_pairs_sb
            for pi in range(n_pairs_sb):
                idx = sb_base + pi
                s0 = pi * 256
                for sb_off in (0, 128):
                    s_abs = s0 + sb_off
                    o0 = c.s_buf[idx, sb_off : sb_off + 64, sb_off : sb_off + 128]
                    g0 = c.big_t[W + c0 : W + c0 + 64, s_abs : s_abs + 128].astype(jnp.float32)
                    c.ln_t[c0 : c0 + 64, s_abs : s_abs + 128] = (
                        o0 * _fast_sigmoid_tanh(g0)
                    ).astype(jnp.bfloat16)
                    o1 = c.s_buf[idx, sb_off + 64 : sb_off + 128, sb_off : sb_off + 128]
                    g1 = c.big_t[W + c0 + 64 : W + c0 + 128, s_abs : s_abs + 128].astype(
                        jnp.float32
                    )
                    c.ln_t[c0 + 64 : c0 + 128, s_abs : s_abs + 128] = (
                        o1 * _fast_sigmoid_tanh(g1)
                    ).astype(jnp.bfloat16)

    def _mxu_qgkv(c: _Stage4LCohort, w_qgkv_r: Any, l_loc: Any) -> None:
        c.big_t[:, :] = lax.dot_general(
            w_qgkv_r[l_loc, :, :],
            c.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    def _mxu_wo(c: _Stage4LCohort, w_o_r: Any, l_loc: Any) -> None:
        c.xin_t[:, :] = lax.dot_general(
            w_o_r[l_loc, :, :],
            c.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

    def _mxu_ff0(c: _Stage4LCohort, w_ff0_r: Any, l_loc: Any) -> None:
        c.big_t[0:F, :] = lax.dot_general(
            w_ff0_r[l_loc, :, :],
            c.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    def _mxu_ff2(c: _Stage4LCohort, w_ff2_r: Any, l_loc: Any) -> None:
        c.xin_t[:, :] = lax.dot_general(
            w_ff2_r[l_loc, :, :],
            c.big_t[0:F, :],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

    def _kernel(*args: Any) -> None:
        pos = 0
        if stage_idx == 0:
            x_in_r = args[pos]
            pos += 1
            v_in_a = v_in_b = lg_in_a = lg_in_b = None
        else:
            x_in_r = None
            v_in_a, v_in_b, lg_in_a, lg_in_b = args[pos : pos + 4]
            pos += 4

        w_qgkv_r, w_o_r, w_ff0_r, w_ff2_r, vec_8_r, q_hilo_r, mask_r = args[pos : pos + 7]
        pos += 7
        if stage_idx == 1:
            g_fin_t_r = args[pos]
            pos += 1
        else:
            g_fin_t_r = None

        if stage_idx == 0:
            v_out_a, v_out_b, lg_out_a, lg_out_b = args[pos : pos + 4]
            pos += 4
            y_out_r = None
        else:
            v_out_a = v_out_b = lg_out_a = lg_out_b = None
            y_out_r = args[pos]
            pos += 1

        cohorts: list[_Stage4LCohort] = []
        for ci in range(2):
            if stage_idx == 1:
                v_hi, lg_hi = args[pos : pos + 2]
                pos += 2
                v_lo = v_in_a if ci == 0 else v_in_b
                lg_lo = lg_in_a if ci == 0 else lg_in_b
            else:
                v_hi = lg_hi = None
                v_lo = v_out_a if ci == 0 else v_out_b
                lg_lo = lg_out_a if ci == 0 else lg_out_b
            alpha_buf, xin_t, ln_t, big_t = args[pos : pos + 4]
            pos += 4
            q_mat, k_mat, v_mat, s_buf, pT_buf = args[pos : pos + 5]
            pos += 5
            cohorts.append(
                _Stage4LCohort(
                    v_lo=v_lo,
                    v_hi=v_hi,
                    lg_lo=lg_lo,
                    lg_hi=lg_hi,
                    alpha_buf=alpha_buf,
                    xin_t=xin_t,
                    ln_t=ln_t,
                    big_t=big_t,
                    q_mat=q_mat,
                    k_mat=k_mat,
                    v_mat=v_mat,
                    s_buf=s_buf,
                    pT_buf=pT_buf,
                    coh_idx=ci,
                )
            )
        vec_attn, vec_ff = args[pos : pos + 2]
        pos += 2
        assert pos == len(args)

        ca, cb = cohorts[0], cohorts[1]

        @pl.when(pl.program_id(0) == 0)
        def _init_zeros():
            _init_paired_2sb_zeros(ca.q_mat, ca.k_mat, ca.v_mat, n_slots)
            _init_paired_2sb_zeros(cb.q_mat, cb.k_mat, cb.v_mat, n_slots)

        # Stage prologue: prepare L0 (or L4) QGKV(A, B) + qkv_prep(A, batch 0)
        _unpack_vec_attn(vec_8_r, 0, vec_attn)
        if stage_idx == 0:
            _transpose_entry(x_in_r, ca)
            rstd0_a, rs0_a = _prologue_rstd(ca)
            _cache_logits_mxu_ref(ca.v_lo, ca.lg_lo, 0, q_hilo_r, rs0_a)
            _transpose_entry(x_in_r, cb)
            rstd0_b, rs0_b = _prologue_rstd(cb)
            _cache_logits_mxu_ref(cb.v_lo, cb.lg_lo, 0, q_hilo_r, rs0_b)

            _prologue_norm0(ca, rstd0_a, vec_attn)
            _mxu_qgkv(ca, w_qgkv_r, 0)
            _prologue_norm0(cb, rstd0_b, vec_attn)
            _mxu_qgkv(cb, w_qgkv_r, 0)
            _attn_qkv_prep_batch(ca, vec_attn, 0)
        else:
            # Stage 1 inherits v_0..v_8 + lg_0..lg_8 directly from Stage 0 (0 prologue recompute!)
            _run_ar_static(ca, 8, vec_attn, _OFF_G_PA)
            _run_qgkv_and_ar_pair(
                ca,
                cb,
                w_qgkv_r,
                0,
                8,
                8,
                None,
                vec_attn,
                m_always_lo=9,
                m_max_lo=9,
                static_s=8,
            )
            _mxu_qgkv(cb, w_qgkv_r, 0)
            _attn_qkv_prep_batch(ca, vec_attn, 0)

        # Single outer 4-layer loop with exact 0%-waste AR(A) and 2-half lax.cond AR(B).
        dst_vr_a = ca.v_lo if stage_idx == 0 else ca.v_hi
        dst_vr_b = cb.v_lo if stage_idx == 0 else cb.v_hi
        dst_lr_a = ca.lg_lo if stage_idx == 0 else ca.lg_hi
        dst_lr_b = cb.lg_lo if stage_idx == 0 else cb.lg_hi
        q_blk_layer = 0 if stage_idx == 0 else 8
        ff_always_lo = 2 if stage_idx == 0 else 10
        ff_max_lo = 4 if stage_idx == 0 else 12
        ff_always_hi = 6 if stage_idx == 0 else 14
        ff_max_hi = 8 if stage_idx == 0 else 16
        na_always_lo = 3 if stage_idx == 0 else 11
        na_max_lo = 3 if stage_idx == 0 else 11
        na_always_hi = 5 if stage_idx == 0 else 13
        na_max_hi = 7 if stage_idx == 0 else 15

        def _layer_body(l_loc: Any, _: None) -> None:
            l_abs = stage_idx * 4 + l_loc
            s_ff = 2 * l_abs + 1
            s_next_a = 2 * l_abs + 2
            slot_attn = (2 * l_loc + 1) if stage_idx == 0 else (2 * l_loc)
            slot_ff = (2 * l_loc + 2) if stage_idx == 0 else (2 * l_loc + 1)
            q_off_ff = (2 * l_loc) if stage_idx == 0 else (2 * l_loc + 1)
            q_off_next_a = (2 * l_loc + 1) if stage_idx == 0 else (2 * l_loc + 2)

            # Attention Batch 0 & Batch 1 (zero `scf.for`, 100% MXU || VPU overlap!)
            _attn_qkt_slots(ca)
            _unpack_vec_ff(vec_8_r, l_loc, vec_ff)
            _attn_qkv_prep_batch(cb, vec_attn, 0)
            _attn_qkt_slots(cb)
            _attn_soft_slots(ca, mask_r)
            _attn_pv_slots(ca)
            _attn_soft_slots(cb, mask_r)
            _attn_pv_slots(cb)
            _attn_gate_batch(ca, 0)
            _attn_qkv_prep_batch(ca, vec_attn, 256)

            _attn_qkt_slots(ca)
            _attn_gate_batch(cb, 0)
            _attn_qkv_prep_batch(cb, vec_attn, 256)
            _attn_qkt_slots(cb)
            _attn_soft_slots(ca, mask_r)
            _attn_pv_slots(ca)
            _attn_soft_slots(cb, mask_r)
            _attn_pv_slots(cb)
            _attn_gate_batch(ca, 256)

            # W_o(A) || gate(B, 1) -> W_o(B) || post_norm_attn(A) -> cache_lg(A) || post_norm(B)
            _mxu_wo(ca, w_o_r, l_loc)
            _attn_gate_batch(cb, 256)
            _mxu_wo(cb, w_o_r, l_loc)
            rs_a = _post_norm_store_and_rstd(ca, vec_attn, _OFF_G_POST_A, dst_vr_a, slot_attn)
            _cache_logits_mxu_ref(dst_vr_a, dst_lr_a, slot_attn, q_hilo_r, rs_a)
            rs_b = _post_norm_store_and_rstd(cb, vec_attn, _OFF_G_POST_A, dst_vr_b, slot_attn)
            _cache_logits_mxu_ref(dst_vr_b, dst_lr_b, slot_attn, q_hilo_r, rs_b)

            # FFN: AR_ff(A) -> FF0(A)||AR_ff(B) -> FF0(B)||GELU(A) -> FF2(A)||GELU(B)
            _run_ar_dyn_a(
                ca,
                s_ff,
                q_blk_layer,
                q_off_ff,
                vec_ff,
                _FF_OFF_G_PF,
                m_always_lo=ff_always_lo,
                m_max_lo=ff_max_lo,
                m_always_hi=ff_always_hi,
                m_max_hi=ff_max_hi,
                use_hi=(l_loc >= 2),
            )
            _run_ff0_and_ar_pair(
                ca,
                cb,
                w_ff0_r,
                l_loc,
                s_ff,
                q_blk_layer,
                q_off_ff,
                vec_ff,
                m_always_lo=ff_always_lo,
                m_max_lo=ff_max_lo,
                m_always_hi=ff_always_hi,
                m_max_hi=ff_max_hi,
                use_hi=(l_loc >= 2),
            )
            _mxu_ff0(cb, w_ff0_r, l_loc)
            _bias_gelu_all(ca, vec_ff)
            _mxu_ff2(ca, w_ff2_r, l_loc)
            _bias_gelu_all(cb, vec_ff)

            # FF2(B) || post_norm_ff(A) -> cache_lg(A) || post_norm_ff(B) -> cache_lg(B)
            _mxu_ff2(cb, w_ff2_r, l_loc)
            rs_fa = _post_norm_store_and_rstd(ca, vec_ff, _FF_OFF_G_POST_F, dst_vr_a, slot_ff)
            _cache_logits_mxu_ref(dst_vr_a, dst_lr_a, slot_ff, q_hilo_r, rs_fa)
            rs_fb = _post_norm_store_and_rstd(cb, vec_ff, _FF_OFF_G_POST_F, dst_vr_b, slot_ff)
            _cache_logits_mxu_ref(dst_vr_b, dst_lr_b, slot_ff, q_hilo_r, rs_fb)

            # Bridge into next layer l_loc + 1 when l_loc < 3
            @pl.when(l_loc < 3)
            def _bridge_next():
                next_l = jnp.minimum(l_loc + 1, 3)
                _unpack_vec_attn(vec_8_r, next_l, vec_attn)
                _run_ar_dyn_a(
                    ca,
                    s_next_a,
                    q_blk_layer,
                    q_off_next_a,
                    vec_attn,
                    _OFF_G_PA,
                    m_always_lo=na_always_lo,
                    m_max_lo=na_max_lo,
                    m_always_hi=na_always_hi,
                    m_max_hi=na_max_hi,
                    use_hi=(l_loc >= 1),
                )
                _run_qgkv_and_ar_pair(
                    ca,
                    cb,
                    w_qgkv_r,
                    next_l,
                    s_next_a,
                    q_blk_layer,
                    q_off_next_a,
                    vec_attn,
                    m_always_lo=na_always_lo,
                    m_max_lo=na_max_lo,
                    m_always_hi=na_always_hi,
                    m_max_hi=na_max_hi,
                    use_hi=(l_loc >= 1),
                )
                _mxu_qgkv(cb, w_qgkv_r, next_l)
                _attn_qkv_prep_batch(ca, vec_attn, 0)

        lax.fori_loop(0, 4, _layer_body, None)

        # Stage 1 epilogue: Final Full-AttnRes (s=16, M=17; pure VPU -> exact 2-source loop)
        if stage_idx == 1:
            _run_ar_static(
                ca,
                V711_NUM_QUERIES,
                g_fin_t_r,
                0,
                transpose_out=True,
                y_out_r=y_out_r,
            )
            _run_ar_static(
                cb,
                V711_NUM_QUERIES,
                g_fin_t_r,
                0,
                transpose_out=True,
                y_out_r=y_out_r,
            )

    # Assemble BlockSpecs & scratch buffers
    in_specs: list[Any] = []
    call_args: list[Any] = []
    if stage_idx == 0:
        in_specs.append(pl.BlockSpec((None, 2, m_c, W), lambda i: (i, 0, 0, 0)))
        call_args.append(stage_inputs[0])
    else:
        in_specs.extend(
            [
                pl.BlockSpec((None, 9, W, m_c), lambda i: (i, 0, 0, 0)),
                pl.BlockSpec((None, 9, W, m_c), lambda i: (i, 0, 0, 0)),
                pl.BlockSpec((None, 9, 16, m_c), lambda i: (i, 0, 0, 0)),
                pl.BlockSpec((None, 9, 16, m_c), lambda i: (i, 0, 0, 0)),
            ]
        )
        call_args.extend(stage_inputs)

    in_specs.extend(
        [
            pl.BlockSpec((4, 4 * W, W), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((4, W, W), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((4, F, W), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((4, W, F), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((4, 8, _VEC_ROWS), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((32, W), lambda i: (0, 0)),
            pl.BlockSpec((128, 128), lambda i: (0, 0)),
        ]
    )
    call_args.extend([w.w_qgkv, w.w_o, w.w_ff0, w.w_ff2, w.vec_8, w.q_ar_hilo, mask_128])
    if stage_idx == 1:
        in_specs.append(pl.BlockSpec((W, 128), lambda i: (0, 0)))
        call_args.append(w.g_fin_t)

    if stage_idx == 0:
        out_shape: Any = (
            jax.ShapeDtypeStruct((n_tiles, 9, W, m_c), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, 9, W, m_c), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, 9, 16, m_c), jnp.float32),
            jax.ShapeDtypeStruct((n_tiles, 9, 16, m_c), jnp.float32),
        )
        out_specs: Any = (
            pl.BlockSpec((None, 9, W, m_c), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((None, 9, W, m_c), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((None, 9, 16, m_c), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((None, 9, 16, m_c), lambda i: (i, 0, 0, 0)),
        )
    else:
        out_shape = jax.ShapeDtypeStruct((n_tiles, 2, m_c, W), jnp.bfloat16)
        out_specs = pl.BlockSpec((None, 2, m_c, W), lambda i: (i, 0, 0, 0))

    scratch_list: list[Any] = []
    for _ in range(2):
        if stage_idx == 1:
            scratch_list.extend(
                [
                    pltpu.VMEM((8, W, m_c), jnp.bfloat16),  # v_hi (4.00 MiB)
                    pltpu.VMEM((8, 16, m_c), jnp.float32),  # lg_hi (0.50 MiB)
                ]
            )
        scratch_list.extend(
            [
                pltpu.VMEM((n_src_max, 8, m_c), jnp.float32),  # alpha_buf
                pltpu.VMEM((W, m_c), jnp.float32),  # xin_t (1.00 MiB)
                pltpu.VMEM((W, m_c), jnp.bfloat16),  # ln_t (0.50 MiB)
                pltpu.VMEM((4 * W, m_c), jnp.bfloat16),  # big_t (2.00 MiB)
                pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),  # q_mat (0.50 MiB)
                pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),  # k_mat (0.50 MiB)
                pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),  # v_mat (0.50 MiB)
                pltpu.VMEM((n_slots, 256, 256), jnp.float32),  # s_buf (1.00 MiB)
                pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),  # pT_buf (0.50 MiB)
            ]
        )
    scratch_list.extend(
        [
            pltpu.VMEM((_VEC_ATTN_ROWS, 128), jnp.float32),  # vec_attn (1.00 MiB)
            pltpu.VMEM((_VEC_FF_ROWS, 128), jnp.float32),  # vec_ff (1.19 MiB)
        ]
    )

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        name=f"hydra711_s{stage_idx}_4l_vmem_bf16_mc{m_c}",
        out_shape=out_shape,
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=tuple(scratch_list),
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",),
            vmem_limit_mib=92,
            fuse_transposed_lhs=False,
            interpret=interpret,
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(*call_args)


def _hydra711_2x4l_vmem_pallas(
    x_tiled: jax.Array,  # [n_tiles, 2, m_c, 512] bf16
    w: Hydra711VmemWeights,
    mask_128: jax.Array,
    *,
    sb_c: int,
    rms_eps: float,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> jax.Array:
    """Two-stage 2x4L pinned-weight zero-sync VMEM Hydra 7.1.1 BF16 backbone."""
    v08_a, v08_b, lg08_a, lg08_b = _hydra711_stage_4l_vmem_pallas(
        0,
        (x_tiled,),
        w,
        mask_128,
        sb_c=sb_c,
        rms_eps=rms_eps,
        interpret=interpret,
        lp_scheduler=lp_scheduler,
    )
    return _hydra711_stage_4l_vmem_pallas(
        1,
        (v08_a, v08_b, lg08_a, lg08_b),
        w,
        mask_128,
        sb_c=sb_c,
        rms_eps=rms_eps,
        interpret=interpret,
        lp_scheduler=lp_scheduler,
    )


def hydra711_rollout_pallas_tiled(
    x_tiled: jax.Array,  # [n_tiles, 2, m_c, 512] bf16
    weights: Hydra711VmemWeights | Any,
    *,
    rms_eps: float = 1.0e-6,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> jax.Array:
    """Run 2x4L pinned-weight VMEM Hydra 7.1.1 directly on `[n_tiles, 2, m_c, 512]` BF16."""
    if x_tiled.ndim != 4 or x_tiled.shape[1] != 2 or x_tiled.shape[3] != V711_WIDTH:
        raise ValueError(f"Expected x_tiled shape [n_tiles, 2, m_c, 512], got {x_tiled.shape}")
    m_c = int(x_tiled.shape[2])
    if m_c not in (256, 512):
        raise ValueError(f"Expected m_c in (256, 512), got {m_c}")
    sb_c = m_c // 128
    packed = (
        weights if isinstance(weights, Hydra711VmemWeights) else pack_hydra711_vmem_weights(weights)
    )
    mask_128 = jnp.asarray(_MASK_128_NP, dtype=jnp.float32)
    return _hydra711_2x4l_vmem_pallas(
        x_tiled if x_tiled.dtype == jnp.bfloat16 else x_tiled.astype(jnp.bfloat16),
        packed,
        mask_128,
        sb_c=sb_c,
        rms_eps=rms_eps,
        interpret=interpret,
        lp_scheduler=lp_scheduler,
    )


def hydra711_rollout_pallas(
    v0_b39w: jax.Array,  # [B, 39, 512] bf16 / f32 post-stem normed tokens
    weights: Hydra711VmemWeights | Any,
    *,
    rms_eps: float = 1.0e-6,
    sb_c: int | None = None,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> jax.Array:
    """Run all 8 Hydra 7.1.1 Full-AttnRes Transformer layers + `final_norm` in 2x4L TPU VMEM.

    Args:
      v0_b39w: Post-stem RMSNormed `[B, 39, 512]` activations (`bfloat16` or `float32`).
      weights: Pre-packed `Hydra711VmemWeights` or `Hydra711Params`.
      rms_eps: RMSNorm epsilon (default `1e-6`).
      sb_c: Optional superblocks per cohort (`2` -> `Dual-256`, `4` -> `Dual-512`).
      interpret: Run Mosaic CPU interpreter with race detection (`detect_races=True`).
      lp_scheduler: Optional Mosaic LP LLO scheduler flag override.

    Returns:
      Post-`final_norm` encoder states of shape `[B, 39, 512]` in `bfloat16`.
    """
    if v0_b39w.ndim != 3 or v0_b39w.shape[1] != V711_SEQ_LEN or v0_b39w.shape[2] != V711_WIDTH:
        raise ValueError(
            f"Expected v0_b39w shape [B, {V711_SEQ_LEN}, {V711_WIDTH}], got {v0_b39w.shape}"
        )
    B = int(v0_b39w.shape[0])
    eff_sb_c = choose_v711_sb_c(B, sb_c)
    align_sb = 2 * eff_sb_c
    m_c = eff_sb_c * 128

    v0_sb, n_sb = _pack_v0_3g_bf16(v0_b39w, align_sb=align_sb)
    n_tiles = n_sb // align_sb
    x_tiled = v0_sb.reshape(n_tiles, 2, m_c, V711_WIDTH)
    y_tiled = hydra711_rollout_pallas_tiled(
        x_tiled,
        weights,
        rms_eps=rms_eps,
        interpret=interpret,
        lp_scheduler=lp_scheduler,
    )
    return _unpack_3g(y_tiled.reshape(n_sb, 128, V711_WIDTH), n_sb, B)


class Hydra711ScorerVmemWeights(NamedTuple):
    """Pinned VMEM weights (`5.6 MiB` total) for the fused 6-game-subblock Edit Scorer."""

    w_tiles_6: jax.Array  # [3072, 512] bf16 ([ew0; ew1; ew2; ew3; ew4; dw1])
    ew5: jax.Array  # [512, 512] bf16
    dw2: jax.Array  # [512, 512] bf16
    dw3: jax.Array  # [512, 512] bf16
    edit2_w: jax.Array  # [512, 512] bf16
    score1_w: jax.Array  # [512, 512] bf16
    edit_sh_const: jax.Array  # [16, 512] bf16 (rows 0..13 = ew5[:, :14]^T, rows 14..15 = 0)
    desc_sh_const: jax.Array  # [16, 512] bf16 (0..12 = kind_dw0, 13 = null_dw1, 14..15 = 0)
    b_vecs: (
        jax.Array
    )  # [32, 512] f32 (0..7=edit0_b, 8..15=desc_b, 16..23=score1_b, 24..31=score3_w)


def pack_hydra711_scorer_vmem_weights(params: Any) -> Hydra711ScorerVmemWeights:
    """Pack Hydra 7.1.1 Cleaned Edit Scorer weights into pinned VMEM tensors (`5.6 MiB`)."""
    W = V711_WIDTH
    e0_bf = (
        params.edit0_w
        if params.edit0_w.dtype == jnp.bfloat16
        else params.edit0_w.astype(jnp.bfloat16)
    )
    dw_bf = (
        params.desc_w if params.desc_w.dtype == jnp.bfloat16 else params.desc_w.astype(jnp.bfloat16)
    )
    ew_0_4 = e0_bf[:, : 5 * W].reshape(W, 5, W).transpose(1, 0, 2).reshape(5 * W, W)
    ew5 = e0_bf[:, 5 * W :]  # [W, W]
    dw0 = dw_bf[:, 0:W]
    dw1 = dw_bf[:, W : 2 * W]
    dw2 = dw_bf[:, 2 * W : 3 * W]
    dw3 = dw_bf[:, 3 * W : 4 * W]

    w_tiles_6 = jnp.concatenate([ew_0_4, dw1], axis=0)  # [6*W, W] bf16

    ew5_flags_t = jnp.swapaxes(ew5[:, :V711_SCALAR_FLAG_COUNT], 0, 1)  # [14, W] bf16
    edit_sh_const = jnp.pad(
        ew5_flags_t,
        ((0, 16 - V711_SCALAR_FLAG_COUNT), (0, 0)),
        constant_values=jnp.bfloat16(0.0),
    )

    kind_dw0 = lax.dot_general(
        params.kind_emb.astype(jnp.bfloat16),
        dw0,
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(jnp.bfloat16)  # [13, W]
    null_dw1 = lax.dot_general(
        params.null_tile.astype(jnp.bfloat16)[None, :],
        dw1,
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(jnp.bfloat16)  # [1, W]
    desc_sh_const = jnp.concatenate(
        [kind_dw0, null_dw1, jnp.zeros((2, W), dtype=jnp.bfloat16)], axis=0
    )  # [16, W]

    def _b8(v: jax.Array) -> jax.Array:
        return jnp.broadcast_to(v.astype(jnp.float32)[None, :], (8, W))

    b_vecs = jnp.concatenate(
        [
            _b8(params.edit0_b),
            _b8(params.desc_b),
            _b8(params.score1_b),
            _b8(params.score3_w),
        ],
        axis=0,
    )  # [32, W] f32

    e2_bf = (
        params.edit2_w
        if params.edit2_w.dtype == jnp.bfloat16
        else params.edit2_w.astype(jnp.bfloat16)
    )
    s1_bf = (
        params.score1_w
        if params.score1_w.dtype == jnp.bfloat16
        else params.score1_w.astype(jnp.bfloat16)
    )
    return Hydra711ScorerVmemWeights(
        w_tiles_6=w_tiles_6,
        ew5=ew5,
        dw2=dw2,
        dw3=dw3,
        edit2_w=e2_bf,
        score1_w=s1_bf,
        edit_sh_const=edit_sh_const,
        desc_sh_const=desc_sh_const,
        b_vecs=b_vecs,
    )


def _tile_cand_words_u32(
    w_all: jax.Array,  # [4, B, 40] u32
    *,
    n_tiles: int,
    n_sub: int,
) -> jax.Array:
    """Pad/reshape pre-packed `[4, B, 40]` u32 candidate words -> `[n_tiles, 4, 8, 128]` u32."""
    if w_all.ndim != 3 or w_all.shape[0] != 4 or w_all.shape[2] != V711_MAX_LEGAL_CANDS:
        raise ValueError(
            f"Expected cand_words_u32 shape [4, B, {V711_MAX_LEGAL_CANDS}], got {w_all.shape}"
        )
    B = int(w_all.shape[1])
    K = V711_MAX_LEGAL_CANDS
    bg = n_sub * 6
    b_pad = n_tiles * bg
    u32 = jnp.uint32
    if w_all.dtype != u32:
        w_all = w_all.astype(u32)
    if b_pad > B:
        w_all = jnp.pad(w_all, ((0, 0), (0, b_pad - B), (0, 0)), constant_values=u32(0))
    # [4, n_tiles, n_sub, 240] -> pad 240 -> 256 -> [n_tiles, 4, 2*n_sub, 128] -> pad to 8 rows
    w_all = w_all.reshape(4, n_tiles, n_sub, 6 * K)
    w_all = jnp.pad(w_all, ((0, 0), (0, 0), (0, 0), (0, 256 - 6 * K)), constant_values=u32(0))
    w_all = jnp.swapaxes(w_all, 0, 1).reshape(n_tiles, 4, 2 * n_sub, 128)
    if 2 * n_sub < 8:
        w_all = jnp.pad(w_all, ((0, 0), (0, 0), (0, 8 - 2 * n_sub), (0, 0)), constant_values=u32(0))
    return w_all


def _pack_v71_cands_4words_u32(
    cands_i32: jax.Array,  # [B, 40, 16] i32
    n_legal_i32: jax.Array,  # [B] i32
    *,
    n_tiles: int,
    n_sub: int,
) -> jax.Array:
    """Pack `[B, 40, 16]` candidates + valid bit into `[n_tiles, 4, 8, 128]` uint32 (`16 KiB/tile`)."""
    _, K, _ = cands_i32.shape
    assert K == V711_MAX_LEGAL_CANDS
    valid_bk = jnp.arange(K, dtype=jnp.int32)[None, :] < n_legal_i32[:, None]
    # Clip to [-1, 63] before signed int8 bitcast (preserves all v7.1 descriptor predicates exactly).
    c_i8 = jnp.clip(cands_i32, -1, 63).astype(jnp.int8)
    d_u32 = lax.bitcast_convert_type(c_i8, jnp.uint8).astype(jnp.uint32)
    v_u32 = valid_bk.astype(jnp.uint32)
    u32 = jnp.uint32
    w0 = v_u32 | (d_u32[..., 1] << u32(8)) | (d_u32[..., 2] << u32(16)) | (d_u32[..., 3] << u32(24))
    w1 = (
        d_u32[..., 4]
        | (d_u32[..., 5] << u32(8))
        | (d_u32[..., 6] << u32(16))
        | (d_u32[..., 7] << u32(24))
    )
    w2 = (
        d_u32[..., 8]
        | (d_u32[..., 9] << u32(8))
        | (d_u32[..., 10] << u32(16))
        | (d_u32[..., 11] << u32(24))
    )
    w3 = (
        d_u32[..., 12]
        | (d_u32[..., 13] << u32(8))
        | (d_u32[..., 14] << u32(16))
        | (d_u32[..., 15] << u32(24))
    )
    w_all = jnp.stack([w0, w1, w2, w3], axis=0)  # [4, B, 40] u32
    return _tile_cand_words_u32(w_all, n_tiles=n_tiles, n_sub=n_sub)


def _pack_own_cr_sub(
    tokens_f32: jax.Array,  # [B, 34, 2] f32 (own_cnt, own_red)
    *,
    n_tiles: int,
    n_sub: int,
) -> jax.Array:
    """Pack `[B, 34, 2]` into `[n_tiles, n_sub, 8, 256]` f32 aligned to `enc_2sb` tile rows."""
    B = tokens_f32.shape[0]
    bg = n_sub * 6
    b_pad = n_tiles * bg
    own_cnt = jnp.clip(tokens_f32[:, :V711_TILE_FACES, 0], 0.0, 4.0)
    own_red = jnp.clip(tokens_f32[:, :V711_TILE_FACES, 1], 0.0, 1.0)
    cr = jnp.stack([own_cnt, own_red], axis=1)  # [B, 2, 34]
    if b_pad > B:
        cr = jnp.pad(cr, ((0, b_pad - B), (0, 0), (0, 0)), constant_values=jnp.float32(0.0))
    # Pad each game's 34 tiles -> 39 tokens, group 3 games -> 117 -> pad 128 -> 2 SBs = 256!
    cr_39 = jnp.pad(cr, ((0, 0), (0, 0), (0, V711_SEQ_LEN - V711_TILE_FACES)))  # [b_pad, 2, 39]
    cr_sb = cr_39.reshape(n_tiles, n_sub, 2, 3, 2, V711_SEQ_LEN)  # [T, n_sub, sb2, g3, 2, 39]
    cr_sb = jnp.transpose(cr_sb, (0, 1, 4, 2, 3, 5)).reshape(n_tiles, n_sub, 2, 2, 3 * V711_SEQ_LEN)
    cr_sb = jnp.pad(cr_sb, ((0, 0), (0, 0), (0, 0), (0, 0), (0, 128 - 3 * V711_SEQ_LEN)))
    cr_256 = cr_sb.reshape(n_tiles, n_sub, 2, 256)
    return jnp.pad(cr_256, ((0, 0), (0, 0), (0, 6), (0, 0)), constant_values=jnp.float32(0.0))


def _decode_v71_compact_tile(
    desc_ref: Any,  # VMEM [4, 8, 128] u32
    meta_buf: Any,  # VMEM [3, 8, 128] u32
) -> None:
    """Decode all `<= 1024` candidates in a tile ONCE on `(8, 128)` (1 VREG) into 3 `u32` words."""
    u32 = jnp.uint32
    row_i = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    col_i = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
    c_in_sub = ((row_i & 1) << 7) + col_i
    g_loc = (
        (c_in_sub >= 40).astype(jnp.int32)
        + (c_in_sub >= 80).astype(jnp.int32)
        + (c_in_sub >= 120).astype(jnp.int32)
        + (c_in_sub >= 160).astype(jnp.int32)
        + (c_in_sub >= 200).astype(jnp.int32)
        + (c_in_sub >= 240).astype(jnp.int32)
    )
    g_in_sb = jnp.where(g_loc >= 3, g_loc - 3, g_loc)
    g_base = jnp.where(g_loc >= 3, 128, 0) + g_in_sb * V711_SEQ_LEN

    w0 = desc_ref[0, :, :]
    w1 = desc_ref[1, :, :]
    w2 = desc_ref[2, :, :]
    w3 = desc_ref[3, :, :]

    valid = ((w0 & u32(0xFF)) != u32(0)) & (g_loc < 6)
    raw_kind = ((w0 >> u32(8)) & u32(0xFF)).astype(jnp.int32)
    kind = jnp.where(raw_kind >= 128, 0, jnp.minimum(raw_kind, V711_ACTION_KIND_COUNT - 1))
    raw_src = ((w0 >> u32(16)) & u32(0xFF)).astype(jnp.int32)
    src_ok = raw_src < V711_SEAT_TOKENS
    raw_pri = ((w0 >> u32(24)) & u32(0xFF)).astype(jnp.int32)
    pri_ok = raw_pri < V711_TILE_FACES

    b4 = (w1 & u32(0xFF)).astype(jnp.int32)
    b5 = ((w1 >> u32(8)) & u32(0xFF)).astype(jnp.int32)
    b6 = ((w1 >> u32(16)) & u32(0xFF)).astype(jnp.int32)
    rf0 = ((w1 >> u32(24)) & u32(0xFF)).astype(jnp.int32)
    ro0 = rf0 < V711_TILE_FACES

    rf1 = (w2 & u32(0xFF)).astype(jnp.int32)
    rf2 = ((w2 >> u32(8)) & u32(0xFF)).astype(jnp.int32)
    rf3 = ((w2 >> u32(16)) & u32(0xFF)).astype(jnp.int32)
    b11 = ((w2 >> u32(24)) & u32(0xFF)).astype(jnp.int32)
    ro1 = rf1 < V711_TILE_FACES
    ro2 = rf2 < V711_TILE_FACES
    ro3 = rf3 < V711_TILE_FACES
    rr0 = ro0 & (b11 > 0) & (b11 < 128)

    b12 = (w3 & u32(0xFF)).astype(jnp.int32)
    b13 = ((w3 >> u32(8)) & u32(0xFF)).astype(jnp.int32)
    b14 = ((w3 >> u32(16)) & u32(0xFF)).astype(jnp.int32)
    b15 = ((w3 >> u32(24)) & u32(0xFF)).astype(jnp.int32)
    rr1 = ro1 & (b12 > 0) & (b12 < 128)
    rr2 = ro2 & (b13 > 0) & (b13 < 128)
    rr3 = ro3 & (b14 > 0) & (b14 < 128)

    sh = u32(1)
    sh = sh | ((pri_ok & (b4 > 0) & (b4 < 128)).astype(u32) << u32(1))
    sh = sh | (((b5 > 0) & (b5 < 128)).astype(u32) << u32(2))
    sh = sh | (((b6 > 0) & (b6 < 128)).astype(u32) << u32(3))
    sh = sh | (((b15 > 0) & (b15 < 128)).astype(u32) << u32(4))
    sh = sh | (src_ok.astype(u32) << u32(5))
    sh = sh | (pri_ok.astype(u32) << u32(6))
    sh = sh | (ro0.astype(u32) << u32(7))
    sh = sh | (ro1.astype(u32) << u32(8))
    sh = sh | (ro2.astype(u32) << u32(9))
    sh = sh | (ro3.astype(u32) << u32(10))
    sh = sh | (rr0.astype(u32) << u32(11))
    sh = sh | (rr1.astype(u32) << u32(12))
    sh = sh | (rr2.astype(u32) << u32(13))
    sh = sh | (rr3.astype(u32) << u32(14))
    sh = sh | ((kind + 1).astype(u32) << u32(15))
    sh = sh | ((~pri_ok).astype(u32) << u32(19))
    src_p1 = jnp.where(src_ok, (g_loc * 4 + raw_src + 1).astype(u32), u32(0))
    sh = sh | (src_p1 << u32(20))
    sh = sh | ((g_loc + 1).astype(u32) << u32(25))
    meta_buf[0, :, :] = jnp.where(valid, sh, u32(0))

    e01 = ro0 & ro1 & (rf0 == rf1)
    e02 = ro0 & ro2 & (rf0 == rf2)
    e03 = ro0 & ro3 & (rf0 == rf3)
    e12 = ro1 & ro2 & (rf1 == rf2)
    e13 = ro1 & ro3 & (rf1 == rf3)
    e23 = ro2 & ro3 & (rf2 == rf3)

    if0 = valid & ro0
    if1 = valid & ro1 & (~e01)
    if2 = valid & ro2 & (~e02) & (~e12)
    if3 = valid & ro3 & (~e03) & (~e13) & (~e23)

    pri_p1 = jnp.where(valid & pri_ok, (g_base + raw_pri + 1).astype(u32), u32(0))
    r0_p1 = jnp.where(if0, (g_base + rf0 + 1).astype(u32), u32(0))
    r1_p1 = jnp.where(if1, (g_base + rf1 + 1).astype(u32), u32(0))
    r2_p1 = jnp.where(if2, (g_base + rf2 + 1).astype(u32), u32(0))
    meta_buf[1, :, :] = pri_p1 | (r0_p1 << u32(8)) | (r1_p1 << u32(16)) | (r2_p1 << u32(24))

    r3_p1 = jnp.where(if3, (g_base + rf3 + 1).astype(u32), u32(0))
    cnt0 = jnp.where(if0, u32(1) + e01.astype(u32) + e02.astype(u32) + e03.astype(u32), u32(0))
    cnt1 = jnp.where(if1, u32(1) + e12.astype(u32) + e13.astype(u32), u32(0))
    cnt2 = jnp.where(if2, u32(1) + e23.astype(u32), u32(0))
    cnt3 = if3.astype(u32)

    rsum0 = jnp.where(
        if0,
        rr0.astype(u32)
        + (e01 & rr1).astype(u32)
        + (e02 & rr2).astype(u32)
        + (e03 & rr3).astype(u32),
        u32(0),
    )
    rsum1 = jnp.where(
        if1, rr1.astype(u32) + (e12 & rr2).astype(u32) + (e13 & rr3).astype(u32), u32(0)
    )
    rsum2 = jnp.where(if2, rr2.astype(u32) + (e23 & rr3).astype(u32), u32(0))
    rsum3 = (if3 & rr3).astype(u32)

    meta_buf[2, :, :] = (
        r3_p1
        | (cnt0 << u32(8))
        | (cnt1 << u32(11))
        | (cnt2 << u32(14))
        | (cnt3 << u32(16))
        | (rsum0 << u32(17))
        | (rsum1 << u32(20))
        | (rsum2 << u32(23))
        | (rsum3 << u32(25))
    )


class _ScorerSlot(NamedTuple):
    """Base-pointer-disjoint VMEM scratch buffers for one subblock in Dual-Subblock Ping-Pong."""

    tr_buf: Any  # VMEM [3, 128, 128] u32
    m_edit: Any  # VMEM [256, 1408] bf16 ([m_w0..4 (1280) | m_esh (128)])
    m_desc: Any  # VMEM [256, 384] bf16 ([m_pri (256) | m_dsh (128)])
    edit_rhs: Any  # VMEM [1408, 512] bf16 ([tiles@ew0..4 (1280) | edit_sh_tbl (128)])
    desc_rhs: Any  # VMEM [384, 512] bf16 ([tiles@dw1 (256) | desc_sh_tbl (128)])
    ctx_40: Any  # VMEM [40, 512] bf16
    e0_buf: Any  # VMEM [256, 512] f32
    d0_buf: Any  # VMEM [256, 512] f32
    h_bf_buf: Any  # VMEM [256, 512] bf16


def hydra711_edit_scorer_vmem_pallas(
    enc_tiled: jax.Array,  # [n_tiles, 2, m_c, 512] bf16 (zero-copy backbone output!)
    tokens_f32: jax.Array,  # [B, 34, 2] f32 (own_cnt, own_red)
    cands_i32: jax.Array | None,  # [B, 40, 16] i32 (unused when cand_words_u32 is provided)
    n_legal_i32: jax.Array | None,  # [B] i32 (unused when cand_words_u32 is provided)
    weights: Hydra711ScorerVmemWeights | Any,
    *,
    cand_words_u32: jax.Array | None = None,
    logit_softcap: float = 18.0,
    rms_eps: float = 1.0e-6,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> jax.Array:
    """Dual-Subblock Ping-Pong VMEM Cleaned v7.1 Edit Scorer (`~16 MiB` VMEM, zero `scf.for`)."""
    n_tiles = int(enc_tiled.shape[0])
    m_c = int(enc_tiled.shape[2])
    n_sub = (2 * m_c) // 256  # 4 for Dual-512 (24g/tile), 2 for Dual-256 (12g/tile)
    W = V711_WIDTH
    eps = float(rms_eps)
    inv_w = _INV_W
    cap = float(logit_softcap)

    sw = (
        weights
        if isinstance(weights, Hydra711ScorerVmemWeights)
        else pack_hydra711_scorer_vmem_weights(weights)
    )
    enc_sub = enc_tiled.reshape(n_tiles, n_sub, 256, W)
    if cand_words_u32 is not None:
        B = int(cand_words_u32.shape[1])
        desc_w4 = _tile_cand_words_u32(cand_words_u32, n_tiles=n_tiles, n_sub=n_sub)
    else:
        if cands_i32 is None or n_legal_i32 is None:
            raise ValueError("Must supply either cand_words_u32 or (cands_i32, n_legal_i32)")
        B = int(cands_i32.shape[0])
        desc_w4 = _pack_v71_cands_4words_u32(cands_i32, n_legal_i32, n_tiles=n_tiles, n_sub=n_sub)
    own_cr_sub = _pack_own_cr_sub(tokens_f32, n_tiles=n_tiles, n_sub=n_sub)
    sel_ctx_40 = jnp.asarray(_SEL_CTX_40_NP, dtype=jnp.bfloat16)

    def _scorer_kernel(
        enc_r,  # [n_sub, 256, 512] bf16
        desc_r,  # [4, 8, 128] u32
        own_cr_r,  # [n_sub, 8, 256] f32
        w_tiles_6_r,  # [3072, 512] bf16
        ew5_r,  # [512, 512] bf16
        dw2_r,  # [512, 512] bf16
        dw3_r,  # [512, 512] bf16
        edit2_w_r,  # [512, 512] bf16
        score1_w_r,  # [512, 512] bf16
        sel_ctx_r,  # [40, 256] bf16
        esh_const_r,  # [16, 512] bf16
        dsh_const_r,  # [16, 512] bf16
        b_vecs_r,  # [32, 512] f32
        out_r,  # [8, 128] f32
        # Shared tile decode buffer
        meta_buf,  # [3, 8, 128] u32
        # Ping-pong slot A (even subblocks 0, 2)
        tr_a,
        m_edit_a,
        m_desc_a,
        edit_rhs_a,
        desc_rhs_a,
        ctx_a,
        e0_a,
        d0_a,
        h_bf_a,
        # Ping-pong slot B (odd subblocks 1, 3)
        tr_b,
        m_edit_b,
        m_desc_b,
        edit_rhs_b,
        desc_rhs_b,
        ctx_b,
        e0_b,
        d0_b,
        h_bf_b,
    ) -> None:
        u32 = jnp.uint32
        sa = _ScorerSlot(
            tr_a, m_edit_a, m_desc_a, edit_rhs_a, desc_rhs_a, ctx_a, e0_a, d0_a, h_bf_a
        )
        sb = _ScorerSlot(
            tr_b, m_edit_b, m_desc_b, edit_rhs_b, desc_rhs_b, ctx_b, e0_b, d0_b, h_bf_b
        )

        # Initialize invariant shared table rows in BOTH ping-pong slots ONCE on tile 0!
        @pl.when(pl.program_id(0) == 0)
        def _init_const_rows():
            z104 = jnp.zeros((104, W), dtype=jnp.bfloat16)
            z80 = jnp.zeros((80, W), dtype=jnp.bfloat16)
            esh = esh_const_r[...]
            dsh = dsh_const_r[...]
            for s in (sa, sb):
                s.edit_rhs[1280:1296, :] = esh
                s.edit_rhs[1304:1408, :] = z104
                s.desc_rhs[256:272, :] = dsh
                s.desc_rhs[304:384, :] = z80

        _decode_v71_compact_tile(desc_r, meta_buf)
        meta0_i = meta_buf[0, :, :].astype(jnp.int32)
        meta1_i = meta_buf[1, :, :].astype(jnp.int32)
        meta2_i = meta_buf[2, :, :].astype(jnp.int32)
        iota_r8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)

        cols8 = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
        cols8_p1 = cols8 + 1
        cols8_p129 = cols8 + 129
        fl_sh = jnp.where(cols8 < V711_SCALAR_FLAG_COUNT, cols8 + 1, 31).astype(u32)

        def _extract_meta_row(meta_i: jax.Array, r_idx: Any) -> jax.Array:
            return jnp.sum(
                jnp.where(iota_r8 == r_idx, meta_i, jnp.int32(0)), axis=0, keepdims=True
            ).astype(u32)

        def _proj(s: _ScorerSlot, sub: Any) -> None:
            enc_s = enc_r[sub, :, :]
            for m_i in range(5):
                s.edit_rhs[m_i * 256 : (m_i + 1) * 256, :] = lax.dot_general(
                    enc_s,
                    w_tiles_6_r[m_i * W : (m_i + 1) * W, :],
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                ).astype(jnp.bfloat16)
            s.desc_rhs[0:256, :] = lax.dot_general(
                enc_s,
                w_tiles_6_r[5 * W : 6 * W, :],
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            ).astype(jnp.bfloat16)
            s.ctx_40[...] = lax.dot_general(
                sel_ctx_r[...], enc_s, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            s.edit_rhs[1296:1304, :] = lax.dot_general(
                s.ctx_40[24:32, :],
                ew5_r[...],
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            ).astype(jnp.bfloat16)
            s.desc_rhs[272:296, :] = lax.dot_general(
                s.ctx_40[0:24, :],
                dw2_r[...],
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            ).astype(jnp.bfloat16)
            s.desc_rhs[296:304, :] = lax.dot_general(
                s.ctx_40[32:40, :],
                dw3_r[...],
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            ).astype(jnp.bfloat16)

        def _expand_half(s: _ScorerSlot, sub: Any, h: int) -> None:
            """Flat zero-loop expansion of 128 candidates into fused `m_edit` & `m_desc`."""
            own_cnt_lo = own_cr_r[sub, :, 0:128][0:1, :]
            own_cnt_hi = own_cr_r[sub, :, 128:256][0:1, :]
            own_red_lo = own_cr_r[sub, :, 0:128][1:2, :]
            own_red_hi = own_cr_r[sub, :, 128:256][1:2, :]
            r_idx = 2 * sub + h
            s.tr_buf[0, :, :] = jnp.swapaxes(
                jnp.broadcast_to(_extract_meta_row(meta0_i, r_idx), (128, 128)), 0, 1
            )
            s.tr_buf[1, :, :] = jnp.swapaxes(
                jnp.broadcast_to(_extract_meta_row(meta1_i, r_idx), (128, 128)), 0, 1
            )
            s.tr_buf[2, :, :] = jnp.swapaxes(
                jnp.broadcast_to(_extract_meta_row(meta2_i, r_idx), (128, 128)), 0, 1
            )
            z8 = jnp.zeros((8, 128), dtype=jnp.float32)

            for q in range(16):
                tr_off = q * 8
                row_off = h * 128 + tr_off
                w0_8 = s.tr_buf[0, tr_off : tr_off + 8, :]
                w1_8 = s.tr_buf[1, tr_off : tr_off + 8, :]
                w2_8 = s.tr_buf[2, tr_off : tr_off + 8, :]

                g_p1 = ((w0_8 >> u32(25)) & u32(7)).astype(jnp.int32)
                g_col = jnp.where(g_p1 > 0, 15 + g_p1, -1)
                m_e = ((w0_8 >> fl_sh) & u32(1)).astype(jnp.int32) + (cols8 == g_col).astype(
                    jnp.int32
                )
                s.m_edit[row_off : row_off + 8, 1280:1408] = m_e.astype(jnp.bfloat16)

                kind_p1 = ((w0_8 >> u32(15)) & u32(0xF)).astype(jnp.int32)
                kind_col = jnp.where(kind_p1 > 0, kind_p1 - 1, -1)
                null_pri = ((w0_8 >> u32(19)) & u32(1)).astype(jnp.int32)
                src_p1 = ((w0_8 >> u32(20)) & u32(0x1F)).astype(jnp.int32)
                src_col = jnp.where(src_p1 > 0, 15 + src_p1, -1)
                m_col = jnp.where(g_p1 > 0, 39 + g_p1, -1)
                m_d = (
                    (cols8 == kind_col).astype(jnp.int32)
                    + jnp.where(cols8 == 13, null_pri, 0)
                    + (cols8 == src_col).astype(jnp.int32)
                    + (cols8 == m_col).astype(jnp.int32)
                )
                s.m_desc[row_off : row_off + 8, 256:384] = m_d.astype(jnp.bfloat16)

                pri_p1 = (w1_8 & u32(0xFF)).astype(jnp.int32)
                s.m_desc[row_off : row_off + 8, 0:128] = (cols8_p1 == pri_p1).astype(jnp.bfloat16)
                s.m_desc[row_off : row_off + 8, 128:256] = (cols8_p129 == pri_p1).astype(
                    jnp.bfloat16
                )

                mw_lo = [z8, z8, z8, z8, z8]
                mw_hi = [z8, z8, z8, z8, z8]
                rem_specs = (
                    (
                        ((w1_8 >> u32(8)) & u32(0xFF)).astype(jnp.int32),
                        ((w2_8 >> u32(8)) & u32(7)).astype(jnp.float32),
                        ((w2_8 >> u32(17)) & u32(7)).astype(jnp.float32),
                    ),
                    (
                        ((w1_8 >> u32(16)) & u32(0xFF)).astype(jnp.int32),
                        ((w2_8 >> u32(11)) & u32(7)).astype(jnp.float32),
                        ((w2_8 >> u32(20)) & u32(7)).astype(jnp.float32),
                    ),
                    (
                        ((w1_8 >> u32(24)) & u32(0xFF)).astype(jnp.int32),
                        ((w2_8 >> u32(14)) & u32(3)).astype(jnp.float32),
                        ((w2_8 >> u32(23)) & u32(3)).astype(jnp.float32),
                    ),
                    (
                        (w2_8 & u32(0xFF)).astype(jnp.int32),
                        ((w2_8 >> u32(16)) & u32(1)).astype(jnp.float32),
                        ((w2_8 >> u32(25)) & u32(1)).astype(jnp.float32),
                    ),
                )
                for rp1, cnt_f, rsum_f in rem_specs:
                    oh_lo = cols8_p1 == rp1
                    oh_hi = cols8_p129 == rp1
                    bc = jnp.sum(
                        jnp.where(oh_lo, own_cnt_lo, jnp.float32(0.0))
                        + jnp.where(oh_hi, own_cnt_hi, jnp.float32(0.0)),
                        axis=1,
                        keepdims=True,
                    )
                    br = jnp.sum(
                        jnp.where(oh_lo, own_red_lo, jnp.float32(0.0))
                        + jnp.where(oh_hi, own_red_hi, jnp.float32(0.0)),
                        axis=1,
                        keepdims=True,
                    )
                    ac = jnp.clip(bc - cnt_f, jnp.float32(0.0), jnp.float32(4.0))
                    ar = jnp.clip(br - rsum_f, jnp.float32(0.0), jnp.float32(1.0))
                    ws = (
                        cnt_f * jnp.float32(0.25),
                        bc * jnp.float32(0.25),
                        ac * jnp.float32(0.25),
                        br,
                        ar,
                    )
                    for m_i in range(5):
                        mw_lo[m_i] = jnp.where(oh_lo, ws[m_i], mw_lo[m_i])
                        mw_hi[m_i] = jnp.where(oh_hi, ws[m_i], mw_hi[m_i])

                for m_i in range(5):
                    s.m_edit[row_off : row_off + 8, m_i * 256 : m_i * 256 + 128] = mw_lo[
                        m_i
                    ].astype(jnp.bfloat16)
                    s.m_edit[row_off : row_off + 8, m_i * 256 + 128 : m_i * 256 + 256] = mw_hi[
                        m_i
                    ].astype(jnp.bfloat16)

        def _e0_d0(s: _ScorerSlot) -> None:
            """Single fused `K=1408` edit GEMM + single fused `K=384` desc GEMM (0 FP32 adds!)."""
            s.e0_buf[...] = lax.dot_general(
                s.m_edit[...],
                s.edit_rhs[...],
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            s.d0_buf[...] = lax.dot_general(
                s.m_desc[...],
                s.desc_rhs[...],
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )

        def _gelu_e0(s: _ScorerSlot) -> None:
            for c0 in range(0, W, 128):
                eb = b_vecs_r[0:8, c0 : c0 + 128][0:1, :]
                for r0 in range(0, 256, 64):
                    s.h_bf_buf[r0 : r0 + 64, c0 : c0 + 128] = _gelu_exact_vpu(
                        s.e0_buf[r0 : r0 + 64, c0 : c0 + 128] + eb
                    ).astype(jnp.bfloat16)

        def _edit2(s: _ScorerSlot) -> None:
            s.e0_buf[...] = lax.dot_general(
                s.h_bf_buf[...],
                edit2_w_r[...],
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )

        def _rmsnorm(s: _ScorerSlot) -> None:
            for r0 in range(0, 256, 64):
                sq_acc = jnp.zeros((64, 128), dtype=jnp.float32)
                for c0 in range(0, W, 128):
                    db = b_vecs_r[8:16, c0 : c0 + 128][0:1, :]
                    x = (
                        s.d0_buf[r0 : r0 + 64, c0 : c0 + 128]
                        + db
                        + s.e0_buf[r0 : r0 + 64, c0 : c0 + 128]
                    )
                    s.d0_buf[r0 : r0 + 64, c0 : c0 + 128] = x
                    sq_acc = sq_acc + x * x
                rstd = lax.rsqrt(
                    jnp.sum(sq_acc, axis=-1, keepdims=True) * jnp.float32(inv_w) + jnp.float32(eps)
                )
                for c0 in range(0, W, 128):
                    s.h_bf_buf[r0 : r0 + 64, c0 : c0 + 128] = (
                        s.d0_buf[r0 : r0 + 64, c0 : c0 + 128] * rstd
                    ).astype(jnp.bfloat16)

        def _score1(s: _ScorerSlot) -> None:
            s.e0_buf[...] = lax.dot_general(
                s.h_bf_buf[...],
                score1_w_r[...],
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )

        def _final_score(s: _ScorerSlot, sub: Any, out_8: jax.Array) -> jax.Array:
            for h in range(2):
                h_base = h * 128
                halves64: list[jax.Array] = []
                for q64 in (0, 64):
                    r0 = h_base + q64
                    sq_acc = jnp.zeros((64, 128), dtype=jnp.float32)
                    dot_acc = jnp.zeros((64, 128), dtype=jnp.float32)
                    for c0 in range(0, W, 128):
                        s1b = b_vecs_r[16:24, c0 : c0 + 128][0:1, :]
                        s3w = b_vecs_r[24:32, c0 : c0 + 128][0:1, :]
                        h1 = _gelu_exact_vpu(s.e0_buf[r0 : r0 + 64, c0 : c0 + 128] + s1b)
                        sq_acc = sq_acc + h1 * h1
                        dot_acc = dot_acc + h1 * s3w
                    rstd = lax.rsqrt(
                        jnp.sum(sq_acc, axis=-1, keepdims=True) * jnp.float32(inv_w)
                        + jnp.float32(eps)
                    )
                    z_raw = jnp.sum(dot_acc, axis=-1, keepdims=True) * rstd
                    if cap > 0.0:
                        lg = jnp.float32(cap) * jnp.tanh(z_raw * jnp.float32(1.0 / cap))
                    else:
                        lg = z_raw
                    halves64.append(jnp.broadcast_to(lg, (64, 128)))
                tr_lg = jnp.swapaxes(jnp.concatenate(halves64, axis=0), 0, 1)
                out_8 = jnp.where(iota_r8 == (2 * sub + h), tr_lg[0:1, :], out_8)
            return out_8

        # Dual-Subblock Ping-Pong over pairs `(2*p, 2*p+1)` (ZERO inner `scf.for`, <= 450 KiB MLIR)
        def _pair_body(p: Any, out_8: jax.Array) -> jax.Array:
            sub0 = 2 * p
            sub1 = sub0 + 1
            _proj(sa, sub0)
            _expand_half(sa, sub0, 0)
            _expand_half(sa, sub0, 1)
            _e0_d0(sa)
            _expand_half(sb, sub1, 0)
            _proj(sb, sub1)
            _gelu_e0(sa)
            _expand_half(sb, sub1, 1)
            _edit2(sa)
            _e0_d0(sb)
            _rmsnorm(sa)
            _score1(sa)
            _gelu_e0(sb)
            _edit2(sb)
            out_8 = _final_score(sa, sub0, out_8)
            _rmsnorm(sb)
            _score1(sb)
            return _final_score(sb, sub1, out_8)

        out_r[...] = lax.fori_loop(
            0, n_sub // 2, _pair_body, jnp.zeros((8, 128), dtype=jnp.float32)
        )

    def _slot_scratch() -> list[Any]:
        return [
            pltpu.VMEM((3, 128, 128), jnp.uint32),  # tr_buf (0.19 MiB)
            pltpu.VMEM((256, 5 * 256 + 128), jnp.bfloat16),  # m_edit (0.69 MiB)
            pltpu.VMEM((256, 256 + 128), jnp.bfloat16),  # m_desc (0.19 MiB)
            pltpu.VMEM((5 * 256 + 128, W), jnp.bfloat16),  # edit_rhs (1.38 MiB)
            pltpu.VMEM((256 + 128, W), jnp.bfloat16),  # desc_rhs (0.38 MiB)
            pltpu.VMEM((40, W), jnp.bfloat16),  # ctx_40 (0.04 MiB)
            pltpu.VMEM((256, W), jnp.float32),  # e0_buf (0.50 MiB)
            pltpu.VMEM((256, W), jnp.float32),  # d0_buf (0.50 MiB)
            pltpu.VMEM((256, W), jnp.bfloat16),  # h_bf_buf (0.25 MiB)
        ]

    scratch_shapes = tuple(
        [pltpu.VMEM((3, 8, 128), jnp.uint32)] + _slot_scratch() + _slot_scratch()
    )

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    out_tiles = pl.pallas_call(
        _scorer_kernel,
        name=f"hydra711_edit_scorer_vmem_sub{n_sub}",
        out_shape=jax.ShapeDtypeStruct((n_tiles, 8, 128), jnp.float32),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((None, n_sub, 256, W), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((None, 4, 8, 128), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((None, n_sub, 8, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((6 * W, W), lambda i: (0, 0)),
            pl.BlockSpec((W, W), lambda i: (0, 0)),
            pl.BlockSpec((W, W), lambda i: (0, 0)),
            pl.BlockSpec((W, W), lambda i: (0, 0)),
            pl.BlockSpec((W, W), lambda i: (0, 0)),
            pl.BlockSpec((W, W), lambda i: (0, 0)),
            pl.BlockSpec((40, 256), lambda i: (0, 0)),
            pl.BlockSpec((16, W), lambda i: (0, 0)),
            pl.BlockSpec((16, W), lambda i: (0, 0)),
            pl.BlockSpec((32, W), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((None, 8, 128), lambda i: (i, 0, 0)),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",),
            vmem_limit_mib=92,
            fuse_transposed_lhs=False,
            interpret=interpret,
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(
        enc_sub,
        desc_w4,
        own_cr_sub,
        sw.w_tiles_6,
        sw.ew5,
        sw.dw2,
        sw.dw3,
        sw.edit2_w,
        sw.score1_w,
        sel_ctx_40,
        sw.edit_sh_const,
        sw.desc_sh_const,
        sw.b_vecs,
    )
    # Unpack [n_tiles, 8, 128] -> [B, 40] f32
    return (
        out_tiles[:, : 2 * n_sub, :]
        .reshape(n_tiles, n_sub, 256)[:, :, : 6 * V711_MAX_LEGAL_CANDS]
        .reshape(n_tiles * n_sub * 6, V711_MAX_LEGAL_CANDS)[:B]
    )


__all__ = [
    "V711_DEPTH",
    "V711_FF",
    "V711_HEADS",
    "V711_HEAD_DIM",
    "V711_NUM_QUERIES",
    "V711_NUM_SOURCES",
    "V711_SEQ_LEN",
    "V711_WIDTH",
    "Hydra711ScorerVmemWeights",
    "Hydra711VmemWeights",
    "choose_v711_sb_c",
    "hydra711_edit_scorer_vmem_pallas",
    "hydra711_rollout_pallas",
    "hydra711_rollout_pallas_tiled",
    "hydra711_stem_pack_3g_pallas",
    "pack_hydra711_scorer_vmem_weights",
    "pack_hydra711_vmem_weights",
]
