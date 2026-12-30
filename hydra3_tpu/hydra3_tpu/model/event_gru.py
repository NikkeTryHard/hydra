from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ..kernels.event_gru_vmem import compute_next_info
from .stem import ParamsDict, _bf16, _f32, _gemm_bf16, _gemm_bf16_to_f32, _tile37_to_face


def _select_event_gru_fused_40_op(
    ops: Mapping[str, Any],
    *,
    want_retro: bool,
    want_retro_residual: bool = False,
) -> Any:
    """Select a padded-40 fused Event-GRU op matching `(want_retro, want_retro_residual)` strictly."""
    want_res = bool(want_retro_residual)
    want_rep = bool(want_retro) and (not want_res)

    def _matches(op_obj: Any) -> bool:
        return (bool(getattr(op_obj, "retro_residual", False)) == want_res) and (
            want_res or (bool(getattr(op_obj, "retro_event_pool", False)) == want_rep)
        )

    eg_op_40: Any = None
    if "event_gru_fused_40" in ops:
        cand_40 = ops["event_gru_fused_40"]
        if _matches(cand_40):
            eg_op_40 = cand_40
        elif want_res and hasattr(cand_40, "retro_res"):
            cand_rr = cand_40.retro_res
            if _matches(cand_rr):
                eg_op_40 = cand_rr
        elif want_rep and hasattr(cand_40, "retro"):
            cand_r = cand_40.retro
            if _matches(cand_r):
                eg_op_40 = cand_r
    if eg_op_40 is None and ops.get("event_gru_fused") is not None:
        cand_f = ops["event_gru_fused"]
        if (
            want_res
            and (not bool(getattr(cand_f, "retro_residual", False)))
            and hasattr(cand_f, "retro_res")
        ):
            eg_op = cand_f.retro_res
        elif (
            want_rep
            and (not bool(getattr(cand_f, "retro_event_pool", False)))
            and hasattr(cand_f, "retro")
        ):
            eg_op = cand_f.retro
        else:
            eg_op = cand_f
        if _matches(eg_op):
            cand_p40 = getattr(eg_op, "padded_40", None)
            if cand_p40 is not None and (
                bool(getattr(cand_p40, "retro_residual", want_res)) == want_res
                and (
                    want_res or (bool(getattr(cand_p40, "retro_event_pool", want_rep)) == want_rep)
                )
            ):
                eg_op_40 = cand_p40
    return eg_op_40


def event_gru_forward(
    params: ParamsDict,
    events_u32: jax.Array,
    event_lens: jax.Array,
    *,
    gru_fp32_matmul: bool = False,
    custom_gru_fn: Any = None,
    custom_gru_tb_fn: Any = None,
    custom_gru_fused_fn: Any = None,
    retro_event_pool: bool = False,
    retro_event_residual: bool = False,
) -> jax.Array:
    """Exact bit-faithful Hydra3 v7.2 Event-GRU front-end -> [B, 39, W] BF16."""
    want_res = bool(retro_event_residual)
    want_retro = bool(retro_event_pool) and (not want_res)
    if custom_gru_fused_fn is not None and (not gru_fp32_matmul):
        fused_fn: Any = None
        if want_res:
            if bool(getattr(custom_gru_fused_fn, "retro_residual", False)):
                fused_fn = custom_gru_fused_fn
            elif hasattr(custom_gru_fused_fn, "retro_res"):
                cand_rr = custom_gru_fused_fn.retro_res
                if bool(getattr(cand_rr, "retro_residual", False)):
                    fused_fn = cand_rr
        else:
            if (not bool(getattr(custom_gru_fused_fn, "retro_residual", False))) and (
                bool(getattr(custom_gru_fused_fn, "retro_event_pool", False)) == want_retro
            ):
                fused_fn = custom_gru_fused_fn
            elif want_retro and hasattr(custom_gru_fused_fn, "retro"):
                cand_r = custom_gru_fused_fn.retro
                if (not bool(getattr(cand_r, "retro_residual", False))) and (
                    bool(getattr(cand_r, "retro_event_pool", False)) == want_retro
                ):
                    fused_fn = cand_r
        if fused_fn is not None:
            base_args = (
                events_u32,
                event_lens,
                params["event_gru.emb_table"],
                params["event_gru.dw1_w"],
                params["event_gru.dw1_b"],
                params["event_gru.dw2_w"],
                params["event_gru.dw2_b"],
                params["event_gru.gru_wx"],
                params["event_gru.gru_wh"],
                params["event_gru.gru_bx"],
                params["event_gru.gru_bh"],
                params["event_gru.w_out_proj"],
            )
            if want_res:
                return fused_fn(
                    *base_args,
                    params["event_gru.retro_alpha"],
                    params["event_gru.w_censor"],
                )
            return fused_fn(*base_args)
    B, T = events_u32.shape
    lens = jnp.clip(event_lens.astype(jnp.int32), 0, T)
    emb = _f32(params["event_gru.emb_table"])
    dw1_w = _f32(params["event_gru.dw1_w"])  # [5, 128], tap 0=t-4 .. tap 4=t
    dw1_b = _f32(params["event_gru.dw1_b"])  # [128]
    dw2_w = _f32(params["event_gru.dw2_w"])  # [5, 128]
    dw2_b = _f32(params["event_gru.dw2_b"])  # [128]
    wx = _f32(params["event_gru.gru_wx"])
    wh = _f32(params["event_gru.gru_wh"])
    bx = _f32(params["event_gru.gru_bx"])
    bh = _f32(params["event_gru.gru_bh"])

    # Native time-major [T, B, ...] Wave-5/6 SOL fast path (T=72 or 96): transposes ONLY events_u32
    # and eliminates ALL 4x [B, T, 384/128] swapaxes!
    if custom_gru_tb_fn is not None and (not gru_fp32_matmul):
        packed_tb = jnp.swapaxes(events_u32.astype(jnp.uint32), 0, 1)  # [T, B] u32
        rel_seat = (packed_tb & jnp.uint32(3)).astype(jnp.int32)
        raw_kind = ((packed_tb >> jnp.uint32(2)) & jnp.uint32(15)).astype(jnp.int32)
        kind = jnp.where(raw_kind > 9, 0, raw_kind)
        tile37 = jnp.minimum(((packed_tb >> jnp.uint32(6)) & jnp.uint32(63)).astype(jnp.int32), 37)
        post_rii = ((packed_tb >> jnp.uint32(12)) & jnp.uint32(1)).astype(jnp.int32)
        turn_b = ((packed_tb >> jnp.uint32(13)) & jnp.uint32(7)).astype(jnp.int32)
        meld_lo = ((packed_tb >> jnp.uint32(16)) & jnp.uint32(63)).astype(jnp.int32)

        face = _tile37_to_face(tile37)
        diff = face - meld_lo
        chi_ok = (
            (kind == 3) & (face >= 0) & (face < 27) & (meld_lo < 27) & (diff >= 0) & (diff <= 2)
        )
        chi_geom = jnp.where(chi_ok, diff + 1, 0)

        ev_valid = (kind != 0).astype(jnp.bfloat16)  # [T, B]
        oh66_tb = (
            jnp.concatenate(
                [
                    jax.nn.one_hot(rel_seat, 4, dtype=jnp.bfloat16),
                    jax.nn.one_hot(kind, 10, dtype=jnp.bfloat16),
                    jax.nn.one_hot(tile37, 38, dtype=jnp.bfloat16),
                    jax.nn.one_hot(turn_b, 8, dtype=jnp.bfloat16),
                    jax.nn.one_hot(post_rii, 2, dtype=jnp.bfloat16),
                    jax.nn.one_hot(chi_geom, 4, dtype=jnp.bfloat16),
                ],
                axis=-1,
            )
            * ev_valid[..., None]
        )  # [T, B, 66] bf16
        x0_tb = lax.dot_general(
            oh66_tb, _bf16(emb), (((2,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )  # [T, B, 128] f32

        x0_pad = jnp.pad(x0_tb, ((4, 0), (0, 0), (0, 0)))
        p1 = dw1_b[None, None, :]
        for k in range(5):
            p1 = p1 + x0_pad[k : k + T, :, :] * dw1_w[k][None, None, :]
        c1 = jax.nn.silu(p1)

        c1_pad = jnp.pad(c1, ((4, 0), (0, 0), (0, 0)))
        p2 = dw2_b[None, None, :]
        for k in range(5):
            p2 = p2 + c1_pad[k : k + T, :, :] * dw2_w[k][None, None, :]
        t_idx = jnp.arange(T, dtype=jnp.int32)[:, None]  # [T, 1]
        t_active = t_idx < lens[None, :]  # [T, B]
        c2_tb = jnp.where(t_active[..., None], jax.nn.silu(p2), 0.0)

        xg_tb = _bf16(
            lax.dot_general(
                _bf16(c2_tb),
                _bf16(wx),
                (((2,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
        )  # [T, B, 384] bf16
        H_tb = custom_gru_tb_fn(xg_tb, wh, bx, bh, lens)  # [T, B, 128] bf16

        sc_valid = t_active & (kind != 0)  # [T, B]
        k_tiles = jnp.arange(34, dtype=jnp.int32)[None, None, :]
        k_seats = jnp.arange(4, dtype=jnp.int32)[None, None, :]
        a_tiles = sc_valid[:, :, None] & (face[:, :, None] == k_tiles)  # [T, B, 34]
        a_seats = (sc_valid & (kind <= 8))[:, :, None] & (
            rel_seat[:, :, None] == k_seats
        )  # [T, B, 4]
        a_glob = sc_valid[:, :, None]  # [T, B, 1]
        A_tb = jnp.concatenate([a_tiles, a_seats, a_glob], axis=-1)  # [T, B, 39]

        A_f = A_tb.astype(jnp.float32)
        cnt = jnp.sum(A_f, axis=0, keepdims=True)
        M_mean_tb = A_f / jnp.maximum(cnt, 1.0)
        t_pos = jnp.arange(T, dtype=jnp.int32)[:, None, None]
        t_last = jnp.max(jnp.where(A_tb, t_pos, -1), axis=0, keepdims=True)
        M_last_tb = (A_tb & (t_pos == t_last)).astype(jnp.float32)
        if want_res:
            next_info, has_next = compute_next_info(events_u32, lens, return_has_next=True)
            has_next_tb = jnp.swapaxes(has_next, 0, 1)  # [T, B] bool
            a_obs_tb = a_tiles & has_next_tb[:, :, None]  # [T, B, 34]
            cnt_obs_tb = jnp.sum(a_obs_tb.astype(jnp.float32), axis=0, keepdims=True)  # [1, B, 34]
            m_obs_tb = a_obs_tb.astype(jnp.float32) / jnp.maximum(cnt_obs_tb, 1.0)  # [T, B, 34]
            cnt_tiles = cnt[0, :, :34]  # [B, 34]
            c_rate = (cnt_tiles - cnt_obs_tb[0]) / jnp.maximum(cnt_tiles, 1.0)  # [B, 34]
            c_bt = has_next.astype(jnp.float32)  # [B, T]
            u_idx = jnp.arange(T, dtype=jnp.int32)[None, None, :]
            t_idx_bt = jnp.arange(T, dtype=jnp.int32)[None, :, None]
            s_diff_obs = (
                (u_idx == next_info[:, :, None]).astype(jnp.float32)
                - (u_idx == t_idx_bt).astype(jnp.float32)
            ) * c_bt[:, :, None]  # [B, T, T] f32
            w_retro_obs_tb = jnp.einsum(
                "btu,tbf->ubf",
                _bf16(s_diff_obs),
                _bf16(m_obs_tb),
                preferred_element_type=jnp.float32,
            )  # [T, B, 34]
            M_both_tb = _bf16(jnp.concatenate([M_mean_tb, M_last_tb], axis=-1))  # [T, B, 78]
            tok_both = lax.dot_general(
                M_both_tb,
                _bf16(H_tb),
                (((0,), (0,)), ((1,), (1,))),
                preferred_element_type=jnp.float32,
            )
            tok_retro = lax.dot_general(
                _bf16(w_retro_obs_tb),
                _bf16(H_tb),
                (((0,), (0,)), ((1,), (1,))),
                preferred_element_type=jnp.float32,
            )  # [B, 34, 128] f32
            retro_alpha = _f32(params["event_gru.retro_alpha"])  # [128]
            w_censor = _f32(params["event_gru.w_censor"])  # [W]
            tok_slot0 = (
                tok_both[:, :39, :].at[:, :34, :].add(tok_retro * retro_alpha[None, None, :])
            )
            eg_tokens_2d = _bf16(jnp.concatenate([tok_slot0, tok_both[:, 39:, :]], axis=-1))
            proj_f32 = _gemm_bf16_to_f32(eg_tokens_2d, params["event_gru.w_out_proj"])
            proj_f32 = proj_f32.at[:, :34, :].add(c_rate[:, :, None] * w_censor[None, None, :])
            return _bf16(proj_f32)
        if want_retro:
            next_info = compute_next_info(events_u32, lens)  # [B, T] i32
            t_v = (jnp.arange(T, dtype=jnp.int32)[None, :] < lens[:, None]).astype(jnp.float32)
            u_idx = jnp.arange(T, dtype=jnp.int32)[None, None, :]
            t_idx_bt = jnp.arange(T, dtype=jnp.int32)[None, :, None]
            s_diff = (
                (u_idx == next_info[:, :, None]).astype(jnp.float32)
                - (u_idx == t_idx_bt).astype(jnp.float32)
            ) * t_v[:, :, None]  # [B, T, T] f32
            w_retro_tiles_tb = jnp.einsum(
                "btu,tbf->ubf",
                _bf16(s_diff),
                _bf16(M_mean_tb[:, :, :34]),
                preferred_element_type=jnp.float32,
            )
            M_slot0_tb = jnp.concatenate([w_retro_tiles_tb, M_mean_tb[:, :, 34:]], axis=-1)
        else:
            M_slot0_tb = M_mean_tb

        M_both_tb = _bf16(jnp.concatenate([M_slot0_tb, M_last_tb], axis=-1))  # [T, B, 78] bf16
        # Direct batched contraction over T (axis 0) with batch B (axis 1) -> [B, 78, 128] f32!
        tok_both = lax.dot_general(
            M_both_tb, _bf16(H_tb), (((0,), (0,)), ((1,), (1,))), preferred_element_type=jnp.float32
        )
        eg_tokens_2d = _bf16(jnp.concatenate([tok_both[:, :39, :], tok_both[:, 39:, :]], axis=-1))
        return _gemm_bf16(eg_tokens_2d, params["event_gru.w_out_proj"])

    packed = events_u32.astype(jnp.uint32)

    # 1. Unpack PublicEventV72 bit-fields (event_gru_detail.cuh:67-86)
    rel_seat = (packed & jnp.uint32(3)).astype(jnp.int32)
    raw_kind = ((packed >> jnp.uint32(2)) & jnp.uint32(15)).astype(jnp.int32)
    kind = jnp.where(raw_kind > 9, 0, raw_kind)
    tile37 = jnp.minimum(((packed >> jnp.uint32(6)) & jnp.uint32(63)).astype(jnp.int32), 37)
    post_rii = ((packed >> jnp.uint32(12)) & jnp.uint32(1)).astype(jnp.int32)
    turn_b = ((packed >> jnp.uint32(13)) & jnp.uint32(7)).astype(jnp.int32)
    meld_lo = ((packed >> jnp.uint32(16)) & jnp.uint32(63)).astype(jnp.int32)

    face = _tile37_to_face(tile37)
    diff = face - meld_lo
    # kPubEvChi == 3 (mahcu/include/mahcu/token_wire_v72.hpp:48)
    chi_ok = (kind == 3) & (face >= 0) & (face < 27) & (meld_lo < 27) & (diff >= 0) & (diff <= 2)
    chi_geom = jnp.where(chi_ok, diff + 1, 0)

    # 2. Additive factored embedding lookup via 1 dense MXU matmul (eliminates 6x colliding
    # HBM scatter-adds into emb_table [66, 128] during backward!).
    ev_valid = (kind != 0).astype(jnp.float32)  # [B, T]
    oh_seat = jax.nn.one_hot(rel_seat, 4, dtype=jnp.float32)
    oh_kind = jax.nn.one_hot(kind, 10, dtype=jnp.float32)
    oh_tile = jax.nn.one_hot(tile37, 38, dtype=jnp.float32)
    oh_turn = jax.nn.one_hot(turn_b, 8, dtype=jnp.float32)
    oh_prii = jax.nn.one_hot(post_rii, 2, dtype=jnp.float32)
    oh_chig = jax.nn.one_hot(chi_geom, 4, dtype=jnp.float32)
    # Concat matches exact emb_table row offsets: 0, 4, 14, 52, 60, 62 (total 66 rows)
    oh66 = (
        jnp.concatenate([oh_seat, oh_kind, oh_tile, oh_turn, oh_prii, oh_chig], axis=-1)
        * ev_valid[..., None]
    )
    if gru_fp32_matmul:
        x0 = lax.dot_general(oh66, emb, (((2,), (0,)), ((), ())), precision=lax.Precision.HIGHEST)
    else:
        # Exact binary {0,1} inputs in BF16 -> single-pass BF16xBF16->FP32 MXU matmul!
        x0 = lax.dot_general(
            _bf16(oh66), _bf16(emb), (((2,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )

    # 3. Two-layer causal DWConv1d(k=5, pad_left=4) + SiLU in FP32
    x0_pad = jnp.pad(x0, ((0, 0), (4, 0), (0, 0)))
    p1 = dw1_b[None, None, :]
    for k in range(5):
        p1 = p1 + x0_pad[:, k : k + T, :] * dw1_w[k][None, None, :]
    c1 = jax.nn.silu(p1)

    c1_pad = jnp.pad(c1, ((0, 0), (4, 0), (0, 0)))
    p2 = dw2_b[None, None, :]
    for k in range(5):
        p2 = p2 + c1_pad[:, k : k + T, :] * dw2_w[k][None, None, :]
    t_idx = jnp.arange(T, dtype=jnp.int32)[None, :]  # [1, T]
    t_active = t_idx < lens[:, None]  # [B, T]
    c2 = jnp.where(t_active[..., None], jax.nn.silu(p2), 0.0)

    # 4. T-step GRU recurrence (T=72 v7.2 or T=96 v7.3; gru_wx/gru_wh are [128, 384] NO TRANSPOSE!)
    if gru_fp32_matmul:
        x_gates = lax.dot_general(
            c2, wx, (((2,), (0,)), ((), ())), precision=lax.Precision.HIGHEST
        )  # [B, T, 384]
    else:
        x_gates = lax.dot_general(
            _bf16(c2), _bf16(wx), (((2,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )

    if custom_gru_fn is not None:
        H = custom_gru_fn(x_gates, wh, bx, bh, t_active)  # [B, T, 128] f32
    else:
        wh_mat = wh if gru_fp32_matmul else _bf16(wh)
        bx_r, bx_z, bx_n = bx[0:128], bx[128:256], bx[256:384]
        bh_r, bh_z, bh_n = bh[0:128], bh[128:256], bh[256:384]

        def _gru_step(
            h_prev: jax.Array, xs: tuple[jax.Array, jax.Array]
        ) -> tuple[jax.Array, jax.Array]:
            xg_t, act_t = xs  # [B, 384], [B]
            if gru_fp32_matmul:
                u_t = lax.dot_general(
                    h_prev, wh_mat, (((1,), (0,)), ((), ())), precision=lax.Precision.HIGHEST
                )
            else:
                u_t = lax.dot_general(
                    _bf16(h_prev),
                    wh_mat,
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
            r = jax.nn.sigmoid(bx_r + bh_r + xg_t[:, 0:128] + u_t[:, 0:128])
            z = jax.nn.sigmoid(bx_z + bh_z + xg_t[:, 128:256] + u_t[:, 128:256])
            n = jnp.tanh(bx_n + xg_t[:, 256:384] + r * (bh_n + u_t[:, 256:384]))
            h_new = (1.0 - z) * n + z * h_prev
            h_new = jnp.where(act_t[:, None], h_new, 0.0)
            return h_new, h_new

        h0 = jnp.zeros((B, 128), dtype=jnp.float32)
        _, H_tb = lax.scan(
            _gru_step,
            h0,
            (jnp.swapaxes(x_gates, 0, 1), jnp.swapaxes(t_active, 0, 1)),
        )  # [T, B, 128]
        H = jnp.swapaxes(H_tb, 0, 1)  # [B, T, 128]

    # 5. Exact branchless MXU Scatter-Mean + Scatter-Last into 39 tokens [B, 39, 256]
    # Active for scatter iff (t < len[b]) & (kind != 0)
    sc_valid = t_active & (kind != 0)  # [B, T]
    k_tiles = jnp.arange(34, dtype=jnp.int32)[None, :, None]  # [1, 34, 1]
    k_seats = jnp.arange(4, dtype=jnp.int32)[None, :, None]  # [1, 4, 1]

    a_tiles = sc_valid[:, None, :] & (face[:, None, :] == k_tiles)  # [B, 34, T]
    # DoraReveal (kind == 9) skips seat tokens 34..37!
    a_seats = (sc_valid & (kind <= 8))[:, None, :] & (rel_seat[:, None, :] == k_seats)  # [B, 4, T]
    a_glob = sc_valid[:, None, :]  # [B, 1, T]
    A = jnp.concatenate([a_tiles, a_seats, a_glob], axis=1)  # [B, 39, T] bool

    A_f = A.astype(jnp.float32)
    cnt = jnp.sum(A_f, axis=-1, keepdims=True)
    M_mean = A_f / jnp.maximum(cnt, 1.0)  # [B, 39, T]

    t_pos = jnp.arange(T, dtype=jnp.int32)[None, None, :]
    t_masked = jnp.where(A, t_pos, -1)
    t_last = jnp.max(t_masked, axis=-1, keepdims=True)
    M_last = (A & (t_pos == t_last)).astype(jnp.float32)  # [B, 39, T]

    if want_res:
        next_info, has_next = compute_next_info(packed, lens, return_has_next=True)  # [B, T]
        a_obs = a_tiles & has_next[:, None, :]  # [B, 34, T]
        cnt_obs = jnp.sum(a_obs.astype(jnp.float32), axis=-1, keepdims=True)  # [B, 34, 1]
        m_obs = a_obs.astype(jnp.float32) / jnp.maximum(cnt_obs, 1.0)  # [B, 34, T]
        cnt_tiles = cnt[:, :34, 0]  # [B, 34]
        c_rate = (cnt_tiles - cnt_obs[:, :, 0]) / jnp.maximum(cnt_tiles, 1.0)  # [B, 34]
        c_bt = has_next.astype(jnp.float32)  # [B, T]
        u_idx = jnp.arange(T, dtype=jnp.int32)[None, None, :]
        t_idx_bt = jnp.arange(T, dtype=jnp.int32)[None, :, None]
        s_diff_obs = (
            (u_idx == next_info[:, :, None]).astype(jnp.float32)
            - (u_idx == t_idx_bt).astype(jnp.float32)
        ) * c_bt[:, :, None]  # [B, T, T] f32
        retro_alpha = _f32(params["event_gru.retro_alpha"])  # [128]
        w_censor = _f32(params["event_gru.w_censor"])  # [W]
        if gru_fp32_matmul:
            w_retro_obs = jnp.einsum(
                "bft,btu->bfu", m_obs, s_diff_obs, precision=lax.Precision.HIGHEST
            )
            tok_mean = jnp.einsum("bkt,btd->bkd", M_mean, H, precision=lax.Precision.HIGHEST)
            tok_last = jnp.einsum("bkt,btd->bkd", M_last, H, precision=lax.Precision.HIGHEST)
            tok_retro = jnp.einsum("bft,btd->bfd", w_retro_obs, H, precision=lax.Precision.HIGHEST)
        else:
            w_retro_obs = jnp.einsum(
                "bft,btu->bfu",
                _bf16(m_obs),
                _bf16(s_diff_obs),
                preferred_element_type=jnp.float32,
            )
            M_both = _bf16(jnp.concatenate([M_mean, M_last], axis=1))  # [B, 78, T] bf16
            tok_both = jnp.einsum(
                "bkt,btd->bkd", M_both, _bf16(H), preferred_element_type=jnp.float32
            )
            tok_mean = tok_both[:, :39, :]
            tok_last = tok_both[:, 39:, :]
            tok_retro = jnp.einsum(
                "bft,btd->bfd", _bf16(w_retro_obs), _bf16(H), preferred_element_type=jnp.float32
            )
        tok_slot0 = tok_mean.at[:, :34, :].add(tok_retro * retro_alpha[None, None, :])
        eg_tokens_2d = _bf16(jnp.concatenate([tok_slot0, tok_last], axis=-1))
        proj_f32 = _gemm_bf16_to_f32(eg_tokens_2d, params["event_gru.w_out_proj"])
        proj_f32 = proj_f32.at[:, :34, :].add(c_rate[:, :, None] * w_censor[None, None, :])
        return _bf16(proj_f32)

    if want_retro:
        next_info = compute_next_info(packed, lens)  # [B, T] i32
        t_v = t_active.astype(jnp.float32)  # [B, T]
        u_idx = jnp.arange(T, dtype=jnp.int32)[None, None, :]
        t_idx_bt = jnp.arange(T, dtype=jnp.int32)[None, :, None]
        s_diff = (
            (u_idx == next_info[:, :, None]).astype(jnp.float32)
            - (u_idx == t_idx_bt).astype(jnp.float32)
        ) * t_v[:, :, None]  # [B, T, T] f32
        if gru_fp32_matmul:
            w_retro_tiles = jnp.einsum(
                "bft,btu->bfu", M_mean[:, :34, :], s_diff, precision=lax.Precision.HIGHEST
            )
        else:
            w_retro_tiles = jnp.einsum(
                "bft,btu->bfu",
                _bf16(M_mean[:, :34, :]),
                _bf16(s_diff),
                preferred_element_type=jnp.float32,
            )
        M_slot0 = jnp.concatenate([w_retro_tiles, M_mean[:, 34:, :]], axis=1)  # [B, 39, T]
    else:
        M_slot0 = M_mean

    if gru_fp32_matmul:
        tok_mean = jnp.einsum("bkt,btd->bkd", M_slot0, H, precision=lax.Precision.HIGHEST)
        tok_last = jnp.einsum("bkt,btd->bkd", M_last, H, precision=lax.Precision.HIGHEST)
        eg_tokens_2d = _bf16(jnp.concatenate([tok_mean, tok_last], axis=-1))
    else:
        # Pack M_slot0 + M_last into ONE native BF16->FP32 MXU contraction (avoids 6-pass FP32 emulation!)
        M_both = _bf16(jnp.concatenate([M_slot0, M_last], axis=1))  # [B, 78, T] bf16
        tok_both = jnp.einsum("bkt,btd->bkd", M_both, _bf16(H), preferred_element_type=jnp.float32)
        eg_tokens_2d = _bf16(jnp.concatenate([tok_both[:, :39, :], tok_both[:, 39:, :]], axis=-1))
    return _gemm_bf16(eg_tokens_2d, params["event_gru.w_out_proj"])  # [B, 39, W] bf16


def reading_target_heads_forward(
    params: ParamsDict,
    encoded: jax.Array,  # [B, 39, W] bf16/f32
) -> tuple[jax.Array, jax.Array]:
    """Actor zero-init ReadingTarget aux heads -> (opp_seat_out [B, 3, 8], tile_dpts_out [B, 34, 3]) f32.

    Reads opponent seat tokens 35..37 and tile tokens 0..33 with pure BF16 MXU VJP and zero
    inference cost (invoked only during training when `reading_target_weight > 0`).
    """
    opp_seats = encoded[:, 35:38, :]  # [B, 3, W]
    tiles = encoded[:, 0:34, :]  # [B, 34, W]
    opp_seat_out = (
        _gemm_bf16_to_f32(opp_seats, params["reading.w_opp_seat"])
        + _f32(params["reading.b_opp_seat"])[None, None, :]
    )
    tile_dpts_out = (
        _gemm_bf16_to_f32(tiles, params["reading.w_tile_dpts"])
        + _f32(params["reading.b_tile_dpts"])[None, None, :]
    )
    return opp_seat_out, tile_dpts_out


@partial(jax.custom_vjp, nondiff_argnums=(1,))
def _unpack_reading_sb(
    proj_sb: jax.Array,  # [n_sb, 128, 11] f32
    orig_B: int,
) -> tuple[jax.Array, jax.Array]:
    """Unpack 3-game `[n_sb, 128, 11]` projected ReadingTarget outputs with single-concat VJP."""
    n_sb = proj_sb.shape[0]
    opp_raw = jnp.stack(
        [proj_sb[:, 35:38, :8], proj_sb[:, 74:77, :8], proj_sb[:, 113:116, :8]], axis=1
    ).reshape(n_sb * 3, 3, 8)[:orig_B]
    tile_raw = jnp.stack(
        [proj_sb[:, 0:34, 8:11], proj_sb[:, 39:73, 8:11], proj_sb[:, 78:112, 8:11]], axis=1
    ).reshape(n_sb * 3, 34, 3)[:orig_B]
    return opp_raw, tile_raw


def _unpack_reading_sb_fwd(proj_sb: jax.Array, orig_B: int):
    outs = _unpack_reading_sb(proj_sb, orig_B)
    return outs, (proj_sb.shape[0], jnp.empty((0,), dtype=proj_sb.dtype))


def _unpack_reading_sb_bwd(
    orig_B: int, res: tuple[int, jax.Array], g_outs: tuple[jax.Array, jax.Array]
):
    n_sb, dt_carrier = res
    d_opp_f = _f32(g_outs[0])
    d_tile_f = _f32(g_outs[1])
    pad_b = n_sb * 3 - orig_B
    if pad_b > 0:
        d_opp_f = jnp.concatenate([d_opp_f, jnp.zeros((pad_b, 3, 8), dtype=jnp.float32)], axis=0)
        d_tile_f = jnp.concatenate([d_tile_f, jnp.zeros((pad_b, 34, 3), dtype=jnp.float32)], axis=0)
    d_opp_3g = d_opp_f.reshape(n_sb, 3, 3, 8)
    d_tile_3g = d_tile_f.reshape(n_sb, 3, 34, 3)

    z_34_8 = jnp.zeros((n_sb, 34, 8), dtype=jnp.float32)
    z_3_3 = jnp.zeros((n_sb, 3, 3), dtype=jnp.float32)
    z_1_11 = jnp.zeros((n_sb, 1, 11), dtype=jnp.float32)
    z_11_11 = jnp.zeros((n_sb, 11, 11), dtype=jnp.float32)

    parts: list[jax.Array] = []
    for g in range(3):
        t_blk = jnp.concatenate([z_34_8, d_tile_3g[:, g, :, :]], axis=-1)
        o_blk = jnp.concatenate([d_opp_3g[:, g, :, :], z_3_3], axis=-1)
        parts.extend([t_blk, z_1_11, o_blk, z_1_11])
    parts.append(z_11_11)
    d_proj_sb = jnp.concatenate(parts, axis=1)
    return (d_proj_sb.astype(dt_carrier.dtype),)


_unpack_reading_sb.defvjp(_unpack_reading_sb_fwd, _unpack_reading_sb_bwd)


def reading_target_heads_forward_sb(
    params: ParamsDict,
    enc_sb: jax.Array,  # [n_sb, 128, W] bf16/f32 (3-game packed!)
    orig_B: int,
) -> tuple[jax.Array, jax.Array]:
    """Zero-unpack 3-game `enc_sb [n_sb, 128, W]` ReadingTarget aux heads (bit-exact to unpacked)."""
    assert enc_sb.ndim == 3 and enc_sb.shape[1] == 128, (
        f"Expected enc_sb [n_sb, 128, W], got {enc_sb.shape}"
    )
    w_read = jnp.concatenate([params["reading.w_opp_seat"], params["reading.w_tile_dpts"]], axis=0)
    proj_sb = _gemm_bf16_to_f32(enc_sb, w_read)  # [n_sb, 128, 11] f32
    opp_raw, tile_raw = _unpack_reading_sb(proj_sb, orig_B)
    opp_seat_out = opp_raw + _f32(params["reading.b_opp_seat"])[None, None, :]
    tile_dpts_out = tile_raw + _f32(params["reading.b_tile_dpts"])[None, None, :]
    return opp_seat_out, tile_dpts_out
