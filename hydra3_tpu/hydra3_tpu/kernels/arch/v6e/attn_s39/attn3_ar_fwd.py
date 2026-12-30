"""Fused Block-AttnRes + attention op builders and standalone wrappers."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from hydra3_tpu.kernels.arch.v6e.attn_s39.pack_utils import (
    _LOG2E,
    _build_packed_128_tables,
    pack_games_3_3d,
    unpack_games_3_3d,
)
from hydra3_tpu.kernels.arch.v6e.attn_s39.s39_bwd import _attn3_fused_ar_bwd_pallas
from hydra3_tpu.kernels.arch.v6e.attn_s39.s39_fwd import _attn3_fused_ar_fwd_pallas


def make_attn3_fused_ar_op(edge_type_39: np.ndarray, *, interpret: bool = False):
    """Build Wave-7 Zero-XLU fused (Block-AttnRes + Pre-Attn RMSNorm + 2-SB Dual-Head Attn + ResAdd)."""
    _, mask_128_np, e128_oh_np, e39_oh_np = _build_packed_128_tables(edge_type_39)
    mask_128_f32 = jnp.asarray(mask_128_np, dtype=jnp.float32)
    e128_oh_bf16 = jnp.asarray(e128_oh_np, dtype=jnp.bfloat16)  # [16, 16384]
    e39_oh_f32 = jnp.asarray(e39_oh_np, dtype=jnp.float32)  # [1521, 16]

    def _expand_b_h_T(b_graph: jax.Array, H: int) -> jax.Array:
        b_128 = (
            lax.dot_general(
                b_graph.astype(jnp.bfloat16),
                e128_oh_bf16,
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            ).reshape(H, 128, 128)
            * jnp.float32(_LOG2E)
            + mask_128_f32[None, :, :]
        )
        return jnp.swapaxes(b_128, 1, 2)  # [H, 128_key, 128_query] f32

    def _fold_db_graph_T(dssum_h_T: jax.Array, H: int) -> jax.Array:
        ds_h = jnp.swapaxes(dssum_h_T, 1, 2)  # [H, 128_query, 128_key] f32
        d39 = ds_h[:, 0:39, 0:39] + ds_h[:, 39:78, 39:78] + ds_h[:, 78:117, 78:117]
        return lax.dot_general(
            d39.reshape(H, 1521),
            e39_oh_f32,
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

    def _choose_sb_tile(n_sb_even: int) -> int:
        return 8 if (n_sb_even % 8 == 0) else (4 if (n_sb_even % 4 == 0) else 2)

    @partial(jax.custom_vjp, nondiff_argnums=(8, 9, 10))
    def _op(
        srcs: tuple[jax.Array, ...],  # M x [n_sb, 128, W] bf16
        q_ar: jax.Array,  # [W] bf16
        gamma_pre_attn: jax.Array,  # [W] bf16
        w_qgkv: jax.Array,  # [4W, W] bf16
        gamma_q: jax.Array,  # [W] bf16
        gamma_k: jax.Array,  # [W] bf16
        b_graph: jax.Array,  # [H, 16] bf16
        w_o: jax.Array,  # [W, W] bf16
        H: int,
        eps: float,
        add_skip: bool,
    ) -> jax.Array:
        n_sb, sb_len, W = srcs[0].shape
        assert sb_len == 128
        pad_sb = n_sb % 2
        n_sb_even = n_sb + pad_sb
        sb_per_tile = _choose_sb_tile(n_sb_even)
        srcs_2d = tuple(
            jnp.pad(s.reshape(n_sb * 128, W).astype(jnp.bfloat16), ((0, pad_sb * 128), (0, 0)))
            if pad_sb
            else s.reshape(n_sb * 128, W).astype(jnp.bfloat16)
            for s in srcs
        )
        q_ar_8w = jnp.broadcast_to(q_ar.astype(jnp.bfloat16)[None, :], (8, W))
        gpa_8w = jnp.broadcast_to(gamma_pre_attn.astype(jnp.bfloat16)[None, :], (8, W))
        gq_t_128 = jnp.broadcast_to(gamma_q.astype(jnp.bfloat16)[:, None], (W, 128))
        gk_t_128 = jnp.broadcast_to(gamma_k.astype(jnp.bfloat16)[:, None], (W, 128))
        b_h_T = _expand_b_h_T(b_graph, H)
        y_2d, _ = _attn3_fused_ar_fwd_pallas(
            srcs_2d,
            q_ar_8w,
            gpa_8w,
            w_qgkv.astype(jnp.bfloat16),
            gq_t_128,
            gk_t_128,
            b_h_T,
            w_o.astype(jnp.bfloat16),
            H=H,
            eps=eps,
            sb_per_tile=sb_per_tile,
            add_skip=add_skip,
            interpret=interpret,
        )
        return y_2d[: n_sb * 128, :].reshape(n_sb, 128, W)

    def _fwd(srcs, q_ar, gamma_pre_attn, w_qgkv, gamma_q, gamma_k, b_graph, w_o, H, eps, add_skip):
        n_sb, sb_len, W = srcs[0].shape
        assert sb_len == 128
        pad_sb = n_sb % 2
        n_sb_even = n_sb + pad_sb
        sb_per_tile = _choose_sb_tile(n_sb_even)
        srcs_2d = tuple(
            jnp.pad(s.reshape(n_sb * 128, W).astype(jnp.bfloat16), ((0, pad_sb * 128), (0, 0)))
            if pad_sb
            else s.reshape(n_sb * 128, W).astype(jnp.bfloat16)
            for s in srcs
        )
        q_ar_8w = jnp.broadcast_to(q_ar.astype(jnp.bfloat16)[None, :], (8, W))
        gpa_8w = jnp.broadcast_to(gamma_pre_attn.astype(jnp.bfloat16)[None, :], (8, W))
        gq_t_128 = jnp.broadcast_to(gamma_q.astype(jnp.bfloat16)[:, None], (W, 128))
        gk_t_128 = jnp.broadcast_to(gamma_k.astype(jnp.bfloat16)[:, None], (W, 128))
        wq_bf = w_qgkv.astype(jnp.bfloat16)
        wo_bf = w_o.astype(jnp.bfloat16)
        b_h_T = _expand_b_h_T(b_graph, H)
        y_2d, lse = _attn3_fused_ar_fwd_pallas(
            srcs_2d,
            q_ar_8w,
            gpa_8w,
            wq_bf,
            gq_t_128,
            gk_t_128,
            b_h_T,
            wo_bf,
            H=H,
            eps=eps,
            sb_per_tile=sb_per_tile,
            add_skip=add_skip,
            interpret=interpret,
        )
        dt_carriers = (
            tuple(jnp.empty((0,), dtype=s.dtype) for s in srcs),
            jnp.empty((0,), dtype=q_ar.dtype),
            jnp.empty((0,), dtype=gamma_pre_attn.dtype),
            jnp.empty((0,), dtype=w_qgkv.dtype),
            jnp.empty((0,), dtype=gamma_q.dtype),
            jnp.empty((0,), dtype=gamma_k.dtype),
            jnp.empty((0,), dtype=b_graph.dtype),
            jnp.empty((0,), dtype=w_o.dtype),
        )
        return y_2d[: n_sb * 128, :].reshape(n_sb, 128, W), (
            srcs_2d,
            lse,
            q_ar_8w,
            gpa_8w,
            wq_bf,
            gq_t_128,
            gk_t_128,
            b_h_T,
            wo_bf,
            dt_carriers,
        )

    def _bwd(H, eps, add_skip, res, dy):
        srcs_2d, lse, q_ar_8w, gpa_8w, wq_bf, gq_t_128, gk_t_128, b_h_T, wo_bf, dt_carriers = res
        dt_srcs, dt_qar, dt_gpa, dt_wq, dt_gq, dt_gk, dt_bg, dt_wo = dt_carriers
        n_sb, sb_len, W = dy.shape
        assert sb_len == 128
        pad_sb = n_sb % 2
        n_sb_even = n_sb + pad_sb
        sb_per_tile = _choose_sb_tile(n_sb_even)
        # 117/128 superblock pad-mask is folded directly INSIDE _attn3_fused_ar_bwd_pallas
        # (ZERO standalone XLA HBM copy on dy!)
        dy_2d = dy.reshape(n_sb * 128, W).astype(jnp.bfloat16)
        if pad_sb:
            dy_2d = jnp.pad(dy_2d, ((0, pad_sb * 128), (0, 0)))

        dsrcs_2d, dqar_8w, dgpa_8w, dwqgkv_t, dgqt, dgkt, dssum_h_T, dwo = (
            _attn3_fused_ar_bwd_pallas(
                srcs_2d,
                dy_2d,
                lse,
                q_ar_8w,
                gpa_8w,
                wq_bf,
                gq_t_128,
                gk_t_128,
                b_h_T,
                wo_bf,
                H=H,
                eps=eps,
                sb_per_tile=sb_per_tile,
                add_skip=add_skip,
                interpret=interpret,
            )
        )
        dsrcs = tuple(
            d[: n_sb * 128, :].reshape(n_sb, 128, W).astype(dt.dtype)
            for d, dt in zip(dsrcs_2d, dt_srcs)
        )
        dq_ar = jnp.sum(dqar_8w, axis=0).astype(dt_qar.dtype)
        dgpa = jnp.sum(dgpa_8w, axis=0).astype(dt_gpa.dtype)
        dwqgkv = jnp.swapaxes(dwqgkv_t, 0, 1).astype(dt_wq.dtype)
        dgq = jnp.sum(dgqt, axis=1).astype(dt_gq.dtype)
        dgk = jnp.sum(dgkt, axis=1).astype(dt_gk.dtype)
        db_graph = _fold_db_graph_T(dssum_h_T, H).astype(dt_bg.dtype)
        return dsrcs, dq_ar, dgpa, dwqgkv, dgq, dgk, db_graph, dwo.astype(dt_wo.dtype)

    _op.defvjp(_fwd, _bwd)
    return _op


def make_attn_s39_prepacked_op(edge_type_39: np.ndarray, *, interpret: bool = False):
    """Standalone pre-packed [n_sb, 128, W] attention wrapper (M=1, add_skip=False)."""
    fused = make_attn3_fused_ar_op(edge_type_39, interpret=interpret)

    def _op(x_sb, gamma_pre_attn, w_qgkv, gamma_q, gamma_k, b_graph, w_o, H, eps):
        q_dummy = jnp.zeros((x_sb.shape[-1],), dtype=jnp.bfloat16)
        return fused(
            (x_sb,), q_dummy, gamma_pre_attn, w_qgkv, gamma_q, gamma_k, b_graph, w_o, H, eps, False
        )

    return _op


def make_attn_s39_packed_op(edge_type_39: np.ndarray, *, interpret: bool = False):
    """Standalone [B, 39, W] attention wrapper (packs/unpacks 3-game [128, 128])."""
    pre_op = make_attn_s39_prepacked_op(edge_type_39, interpret=interpret)

    def _op(attn_in, gamma_pre_attn, w_qgkv, gamma_q, gamma_k, b_graph, w_o, H, eps):
        B = attn_in.shape[0]
        align_sb = 8 if B >= 24 else (4 if B >= 12 else 2)
        x_sb, n_sb, _ = pack_games_3_3d(attn_in, align_sb=align_sb)
        y_sb = pre_op(x_sb, gamma_pre_attn, w_qgkv, gamma_q, gamma_k, b_graph, w_o, H, eps)
        return unpack_games_3_3d(y_sb, n_sb, B)

    return _op
