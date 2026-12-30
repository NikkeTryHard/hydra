"""TPU v6e backbone Pallas kernels: vert_norm_fwd."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels.attn_s39_packed import _LOG2E

from .vert_common import _sum8, _sum8_32


def _ar_rmsnorm_fwd_cohort(
    src_refs: tuple[Any, ...],
    cache_ids: tuple[int | None, ...],
    sub_idx: int,
    logit_row: int,
    qar_t_r,
    g_t_ref,
    g_layer: int | None,
    rstd_cache,
    logits_cache,
    xin_t_buf,
    out_t_buf,
    *,
    W: int,
    sb_c: int,
    eps: float,
    transpose_out: bool = False,
    row_off: int = 0,
    loop_emb_t_ref=None,
) -> None:
    """Zero-XLU FP32-`xin_t` Block-AttnRes + RMSNorm with 4x hoisted `qh` & `gh` (bit-exact vs rollout!)."""
    M = len(src_refs)
    inv_w = 1.0 / float(W)

    if M == 1 and loop_emb_t_ref is None:
        cid0 = cache_ids[0]
        if cid0 is not None and rstd_cache is not None:
            rpa_list = [
                rstd_cache[cid0, :, sb * 128 : sb * 128 + 128][0:1, :] for sb in range(sb_c)
            ]
        else:
            rpa_list = []
            for sb in range(sb_c):
                s0 = sb * 128
                acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
                for c0 in range(0, W, 64):
                    xh = src_refs[0][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                    acc8 = acc8 + _sum8(xh * xh)
                rpa_list.append(lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps))
        for c0 in range(0, W, 64):
            gh = (
                g_t_ref[c0 : c0 + 64, :].astype(jnp.float32)
                if g_layer is None
                else g_t_ref[g_layer, c0 : c0 + 64, :].astype(jnp.float32)
            )
            for sb in range(sb_c):
                s0 = sb * 128
                xh = src_refs[0][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                out_t_buf[c0 : c0 + 64, s0 : s0 + 128] = (xh * rpa_list[sb] * gh).astype(
                    jnp.bfloat16
                )
        return

    if M == 1:
        assert g_layer is not None
        rpa_list = []
        for sb in range(sb_c):
            s0 = sb * 128
            acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
            for c0 in range(0, W, 64):
                xm = src_refs[0][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32) + loop_emb_t_ref[
                    g_layer, c0 : c0 + 64, :
                ].astype(jnp.float32)
                xin_t_buf[c0 : c0 + 64, s0 : s0 + 128] = xm
                acc8 = acc8 + _sum8(xm * xm)
            rpa_list.append(lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps))
    else:
        # Pass 0: hoist `qh` across all `sb_c` SBs for any uncached `cur` source (4x fewer qar VLDs!)
        uncached_logits: dict[int, list[jax.Array]] = {}
        for k in range(M):
            if cache_ids[k] is None:
                sq_acc8 = [jnp.zeros((8, 128), dtype=jnp.float32) for _ in range(sb_c)]
                dot_acc8 = [jnp.zeros((8, 128), dtype=jnp.float32) for _ in range(sb_c)]
                for c0 in range(0, W, 32):
                    qh = qar_t_r[sub_idx, c0 : c0 + 32, :].astype(jnp.float32)
                    for sb in range(sb_c):
                        s0 = sb * 128
                        xh = src_refs[k][c0 : c0 + 32, s0 : s0 + 128].astype(jnp.float32)
                        sq_acc8[sb] = sq_acc8[sb] + _sum8_32(xh * xh)
                        dot_acc8[sb] = dot_acc8[sb] + _sum8_32(xh * qh)
                lk_list = []
                for sb in range(sb_c):
                    cur_rstd1 = lax.rsqrt(jnp.sum(sq_acc8[sb], axis=0, keepdims=True) * inv_w + eps)
                    lk_list.append(jnp.sum(dot_acc8[sb], axis=0, keepdims=True) * cur_rstd1)
                uncached_logits[k] = lk_list

        # Pass 1: materialize FP32 `xm` ONCE into `xin_t_buf` + compute RMS denominator
        rpa_list = []
        for sb in range(sb_c):
            s0 = sb * 128
            logits = []
            for k in range(M):
                cid = cache_ids[k]
                if cid is None:
                    logits.append(uncached_logits[k][sb])
                else:
                    logits.append(logits_cache[cid, :, s0 : s0 + 128][logit_row : logit_row + 1, :])
            mx = logits[0]
            for k in range(1, M):
                mx = jnp.maximum(mx, logits[k])
            exps = [jnp.exp2((logits[k] - mx) * _LOG2E) for k in range(M)]
            inv_s = lax.reciprocal(sum(exps))
            alphas = [exps[k] * inv_s for k in range(M)]

            acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
            for c0 in range(0, W, 64):
                xm = src_refs[0][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32) * alphas[0]
                for k in range(1, M):
                    xm = (
                        xm
                        + src_refs[k][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32) * alphas[k]
                    )
                if loop_emb_t_ref is not None:
                    assert g_layer is not None
                    xm = xm + loop_emb_t_ref[g_layer, c0 : c0 + 64, :].astype(jnp.float32)
                xin_t_buf[c0 : c0 + 64, s0 : s0 + 128] = xm
                acc8 = acc8 + _sum8(xm * xm)
            rpa_list.append(lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps))

    # Pass 2 (`c0` outer, `sb` inner): hoists `gh` 4x AND maximizes store-to-load distance on `xin_t_buf`!
    if transpose_out:
        for c0 in range(0, W, 128):
            gh0_bf = (
                g_t_ref[c0 : c0 + 64, :] if g_layer is None else g_t_ref[g_layer, c0 : c0 + 64, :]
            )
            gh1_bf = (
                g_t_ref[c0 + 64 : c0 + 128, :]
                if g_layer is None
                else g_t_ref[g_layer, c0 + 64 : c0 + 128, :]
            )
            for sb in range(sb_c):
                s0 = sb * 128
                rpa = rpa_list[sb]
                h0 = (
                    xin_t_buf[c0 : c0 + 64, s0 : s0 + 128] * rpa * gh0_bf.astype(jnp.float32)
                ).astype(jnp.bfloat16)
                h1 = (
                    xin_t_buf[c0 + 64 : c0 + 128, s0 : s0 + 128] * rpa * gh1_bf.astype(jnp.float32)
                ).astype(jnp.bfloat16)
                out_t_buf[row_off + s0 : row_off + s0 + 128, c0 : c0 + 128] = jnp.swapaxes(
                    jnp.concatenate([h0, h1], axis=0), 0, 1
                )
    else:
        for c0 in range(0, W, 64):
            gh = (
                g_t_ref[c0 : c0 + 64, :].astype(jnp.float32)
                if g_layer is None
                else g_t_ref[g_layer, c0 : c0 + 64, :].astype(jnp.float32)
            )
            for sb in range(sb_c):
                s0 = sb * 128
                out_t_buf[c0 : c0 + 64, s0 : s0 + 128] = (
                    xin_t_buf[c0 : c0 + 64, s0 : s0 + 128] * rpa_list[sb] * gh
                ).astype(jnp.bfloat16)


def _ar_rmsnorm_recomp_tile(
    src_refs: tuple[Any, ...],
    cache_ids: tuple[int | None, ...],
    q_read_slot: int,
    logit_row: int,
    qar_t_r,
    g_t_ref,
    g_slot: int | None,
    rstd_cache,
    logits_cache,
    xin_t_buf,
    ln_t_buf,
    meta_t_buf,
    *,
    W: int,
    sb_c: int,
    eps: float,
    loop_emb_t_ref=None,
) -> None:
    """Zero-XLU Block-AttnRes + Pre-Norm Recomp (4x hoisted `qh` & `gh`, skips M==1 xin_t write)."""
    M = len(src_refs)
    inv_w = 1.0 / float(W)

    if M == 1:
        cid0 = cache_ids[0]
        if loop_emb_t_ref is not None:
            assert g_slot is not None
            for sb in range(sb_c):
                s0 = sb * 128
                acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
                for c0 in range(0, W, 64):
                    xm = src_refs[0][c0 : c0 + 64, s0 : s0 + 128].astype(
                        jnp.float32
                    ) + loop_emb_t_ref[g_slot, c0 : c0 + 64, :].astype(jnp.float32)
                    xin_t_buf[c0 : c0 + 64, s0 : s0 + 128] = xm
                    acc8 = acc8 + _sum8(xm * xm)
                rpa1 = lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps)
                meta_t_buf[0, :, s0 : s0 + 128] = jnp.broadcast_to(rpa1, (8, 128))
        else:
            for sb in range(sb_c):
                s0 = sb * 128
                if cid0 is not None and rstd_cache is not None:
                    meta_t_buf[0, :, s0 : s0 + 128] = rstd_cache[cid0, :, s0 : s0 + 128]
                else:
                    acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
                    for c0 in range(0, W, 64):
                        xh = src_refs[0][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                        acc8 = acc8 + _sum8(xh * xh)
                    rpa1 = lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps)
                    meta_t_buf[0, :, s0 : s0 + 128] = jnp.broadcast_to(rpa1, (8, 128))
    else:
        # Pass 0: hoist `qh` across all `sb_c` SBs for any uncached `cur` source (4x fewer qar VLDs!)
        uncached_rk: dict[int, list[jax.Array]] = {}
        uncached_lk: dict[int, list[jax.Array]] = {}
        for k in range(M):
            if cache_ids[k] is None:
                src_k = src_refs[k]
                sq_acc8 = [jnp.zeros((8, 128), dtype=jnp.float32) for _ in range(sb_c)]
                dot_acc8 = [jnp.zeros((8, 128), dtype=jnp.float32) for _ in range(sb_c)]
                for c0 in range(0, W, 32):
                    qh = qar_t_r[q_read_slot, c0 : c0 + 32, :].astype(jnp.float32)
                    for sb in range(sb_c):
                        s0 = sb * 128
                        xh = src_k[c0 : c0 + 32, s0 : s0 + 128].astype(jnp.float32)
                        sq_acc8[sb] = sq_acc8[sb] + _sum8_32(xh * xh)
                        dot_acc8[sb] = dot_acc8[sb] + _sum8_32(xh * qh)
                rk_list = []
                lk_list = []
                for sb in range(sb_c):
                    rk1 = lax.rsqrt(jnp.sum(sq_acc8[sb], axis=0, keepdims=True) * inv_w + eps)
                    lk1 = jnp.sum(dot_acc8[sb], axis=0, keepdims=True) * rk1
                    rk_list.append(jnp.broadcast_to(rk1, (8, 128)))
                    lk_list.append(lk1)
                uncached_rk[k] = rk_list
                uncached_lk[k] = lk_list

        for sb in range(sb_c):
            s0 = sb * 128
            logits = []
            for k in range(M):
                cid = cache_ids[k]
                if cid is None:
                    rk8 = uncached_rk[k][sb]
                    lk1 = uncached_lk[k][sb]
                else:
                    rk8 = rstd_cache[cid, :, s0 : s0 + 128]
                    lk1 = logits_cache[cid, :, s0 : s0 + 128][logit_row : logit_row + 1, :]
                meta_t_buf[1 + k, :, s0 : s0 + 128] = rk8
                meta_t_buf[1 + M + k, :, s0 : s0 + 128] = jnp.broadcast_to(lk1, (8, 128))
                logits.append(lk1)

            mx = logits[0]
            for k in range(1, M):
                mx = jnp.maximum(mx, logits[k])
            exps = [jnp.exp2((logits[k] - mx) * _LOG2E) for k in range(M)]
            inv_s = lax.reciprocal(sum(exps))
            alphas1 = []
            for k in range(M):
                ak1 = exps[k] * inv_s
                meta_t_buf[1 + 2 * M + k, :, s0 : s0 + 128] = jnp.broadcast_to(ak1, (8, 128))
                alphas1.append(ak1)

            acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
            for c0 in range(0, W, 64):
                xm = src_refs[0][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32) * alphas1[0]
                for k in range(1, M):
                    xm = (
                        xm
                        + src_refs[k][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32) * alphas1[k]
                    )
                if loop_emb_t_ref is not None:
                    assert g_slot is not None
                    xm = xm + loop_emb_t_ref[g_slot, c0 : c0 + 64, :].astype(jnp.float32)
                xin_t_buf[c0 : c0 + 64, s0 : s0 + 128] = xm
                acc8 = acc8 + _sum8(xm * xm)
            rpa1 = lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps)
            meta_t_buf[0, :, s0 : s0 + 128] = jnp.broadcast_to(rpa1, (8, 128))

    # Hoist `gh` across all SBs AND maximize store-to-load distance on `xin_t_buf`
    if ln_t_buf is not None:
        for c0 in range(0, W, 64):
            gh = (
                g_t_ref[c0 : c0 + 64, :].astype(jnp.float32)
                if g_slot is None
                else g_t_ref[g_slot, c0 : c0 + 64, :].astype(jnp.float32)
            )
            for sb in range(sb_c):
                s0 = sb * 128
                rpa1 = meta_t_buf[0, 0:1, s0 : s0 + 128]
                if M == 1 and loop_emb_t_ref is None:
                    xm = src_refs[0][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                else:
                    xm = xin_t_buf[c0 : c0 + 64, s0 : s0 + 128]
                ln_t_buf[c0 : c0 + 64, s0 : s0 + 128] = (xm * rpa1 * gh).astype(jnp.bfloat16)
