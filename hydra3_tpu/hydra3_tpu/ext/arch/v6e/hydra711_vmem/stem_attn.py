"""Hydra 7.1.1 VMEM stem/3g-pack kernel and 4-layer stage VPU helpers."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.ext.arch.v6e.hydra711_vmem.op import (
    _lp_kw,
    _sum4,
    _sum8,
    _tile4,
    _tile8,
)
from hydra3_tpu.ext.arch.v6e.hydra711_vmem.pack_weights import (
    _INV_W,
    _OFF_G_PA,
    _VEC_ATTN_ROWS,
    _VEC_FF_ROWS,
    V711_SEQ_LEN,
    V711_TOKEN_WIDTH,
    V711_WIDTH,
    Hydra711VmemWeights,
    _q_row_for_s,
    _Stage4LCohort,
    choose_v711_sb_c,
)
from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu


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


def _deferred_rollout_pallas_tiled(*args: Any, **kwargs: Any) -> Any:
    from hydra3_tpu.ext.arch.v6e.hydra711_vmem.mega_kernel import hydra711_rollout_pallas_tiled

    return hydra711_rollout_pallas_tiled(*args, **kwargs)


hydra711_rollout_pallas_tiled = _deferred_rollout_pallas_tiled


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


def _make_stage4l_vpu_helpers(
    *,
    sb_c: int,
    W: int,
    inv_w: float,
    eps: float,
    inv_sqrt_w: float,
    log2e: float,
) -> dict[str, Any]:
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

    return {
        "_unpack_vec_attn": _unpack_vec_attn,
        "_unpack_vec_ff": _unpack_vec_ff,
        "_transpose_entry": _transpose_entry,
        "_prologue_rstd": _prologue_rstd,
        "_prologue_norm0": _prologue_norm0,
        "_cache_logits_mxu_ref": _cache_logits_mxu_ref,
        "_post_norm_store_and_rstd": _post_norm_store_and_rstd,
        "_ar_softmax_static": _ar_softmax_static,
        "_ar_softmax_dyn": _ar_softmax_dyn,
        "_build_flat_src_plan": _build_flat_src_plan,
        "_ar_mix_c32_flat": _ar_mix_c32_flat,
        "_ar_mix_quarter": _ar_mix_quarter,
        "_ar_mix_flat_loop": _ar_mix_flat_loop,
    }
