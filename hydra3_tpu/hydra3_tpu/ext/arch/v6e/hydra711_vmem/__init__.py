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

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.ext.arch.v6e.hydra711_vmem.mega_kernel import hydra711_rollout_pallas_tiled
from hydra3_tpu.ext.arch.v6e.hydra711_vmem.op import (
    _SEL_CTX_40_NP,
    _gelu_exact_vpu,
    _lp_kw,
)
from hydra3_tpu.ext.arch.v6e.hydra711_vmem.pack_weights import (
    _INV_W,
    V711_DEPTH,
    V711_FF,
    V711_HEAD_DIM,
    V711_HEADS,
    V711_MAX_LEGAL_CANDS,
    V711_NUM_QUERIES,
    V711_NUM_SOURCES,
    V711_SCALAR_FLAG_COUNT,
    V711_SEQ_LEN,
    V711_WIDTH,
    Hydra711ScorerVmemWeights,
    Hydra711VmemWeights,
    _decode_v71_compact_tile,
    _pack_own_cr_sub,
    _pack_v71_cands_4words_u32,
    _tile_cand_words_u32,
    choose_v711_sb_c,
    pack_hydra711_scorer_vmem_weights,
    pack_hydra711_vmem_weights,
)
from hydra3_tpu.ext.arch.v6e.hydra711_vmem.stem_attn import (
    hydra711_rollout_pallas,
    hydra711_stem_pack_3g_pallas,
)
from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu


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
