from __future__ import annotations

from typing import Any, overload

import jax
import jax.numpy as jnp
from jax import lax

from ..config import (
    HEAD_DIM,
    MAX_ATTNRES_SOURCES,
    SEQ_LEN,
    V72ModelConfig,
    attnres_source_slots,
    supports_vertical_vmem_backbone,
)
from ..kernels.stem_pack_3g_packed_vmem import unpack_tok_pub_packed_jax
from ..s3_symmetry import sanitize_tok_pub_s3, sanitize_tok_pub_s3_packed
from .event_gru import event_gru_forward
from .stem import (
    _EDGE_TYPE_39X39,
    _EDGE_TYPE_39X39_DIRECTED,
    ParamsDict,
    _bf16,
    _block_attnres,
    _compute_stem_r0,
    _f32,
    _fn_accepts_kwarg,
    _gemm_bf16,
    _rmsnorm_bf16,
)


@overload
def backbone_forward(
    params: ParamsDict,
    cfg: V72ModelConfig,
    tokens_bf16: jax.Array | None = None,
    events_u32: jax.Array | None = None,
    event_lens: jax.Array | None = None,
    *,
    tokens_packed: tuple[jax.Array, jax.Array] | None = None,
    tokens_priv_extra_bf16: jax.Array | None = None,
    tokens_ext_bf16: jax.Array | None = None,
    gru_fp32_matmul: bool = False,
    kernel_ops: dict[str, Any] | None = None,
    tap_stage: None = None,
    stop_grad_tap_tail: bool = True,
) -> jax.Array: ...


@overload
def backbone_forward(
    params: ParamsDict,
    cfg: V72ModelConfig,
    tokens_bf16: jax.Array | None = None,
    events_u32: jax.Array | None = None,
    event_lens: jax.Array | None = None,
    *,
    tokens_packed: tuple[jax.Array, jax.Array] | None = None,
    tokens_priv_extra_bf16: jax.Array | None = None,
    tokens_ext_bf16: jax.Array | None = None,
    gru_fp32_matmul: bool = False,
    kernel_ops: dict[str, Any] | None = None,
    tap_stage: int,
    stop_grad_tap_tail: bool = True,
) -> tuple[jax.Array, jax.Array]: ...


def backbone_forward(
    params: ParamsDict,
    cfg: V72ModelConfig,
    tokens_bf16: jax.Array | None = None,
    events_u32: jax.Array | None = None,
    event_lens: jax.Array | None = None,
    *,
    tokens_packed: tuple[jax.Array, jax.Array] | None = None,
    tokens_priv_extra_bf16: jax.Array | None = None,
    tokens_ext_bf16: jax.Array | None = None,
    gru_fp32_matmul: bool = False,
    kernel_ops: dict[str, Any] | None = None,
    tap_stage: int | None = None,
    stop_grad_tap_tail: bool = True,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Exact Hydra3 v7.2/v7.3 Spatial+Temporal Stem + Block-AttnRes Transformer -> encoded [B, 39, W] BF16."""
    ops = kernel_ops or {}
    if tokens_packed is not None:
        tok_tile_u32, tok_meta_bf16 = tokens_packed
        tok_meta_in = (
            sanitize_tok_pub_s3_packed(tok_meta_bf16) if cfg.enable_s3_equiv else tok_meta_bf16
        )
        tokens_bf16 = unpack_tok_pub_packed_jax(
            tok_tile_u32,
            tok_meta_in,
            s3_zero_suited_green=bool(cfg.enable_s3_equiv),
        )
    else:
        assert tokens_bf16 is not None, "Either tokens_bf16 or tokens_packed must be provided"
        if tokens_bf16.dtype == jnp.uint16:
            tokens_bf16 = lax.bitcast_convert_type(tokens_bf16, jnp.bfloat16)
        if cfg.enable_s3_equiv:
            tokens_bf16 = sanitize_tok_pub_s3(tokens_bf16)
    if tokens_priv_extra_bf16 is not None and tokens_priv_extra_bf16.dtype == jnp.uint16:
        tokens_priv_extra_bf16 = lax.bitcast_convert_type(tokens_priv_extra_bf16, jnp.bfloat16)
    if tokens_ext_bf16 is not None and tokens_ext_bf16.dtype == jnp.uint16:
        tokens_ext_bf16 = lax.bitcast_convert_type(tokens_ext_bf16, jnp.bfloat16)
    B, S, _ = tokens_bf16.shape
    assert S == SEQ_LEN
    W = cfg.width
    H = cfg.heads
    F = cfg.ff_dim
    eps = cfg.rms_eps
    edge_idx = jnp.asarray(
        _EDGE_TYPE_39X39_DIRECTED if cfg.directed_graph_bias else _EDGE_TYPE_39X39,
        dtype=jnp.int32,
    )

    # 1. Event-GRU (if enabled and events passed)
    eg_proj = None
    if cfg.enable_event_gru and events_u32 is not None and event_lens is not None:
        eg_proj = event_gru_forward(
            params,
            events_u32,
            event_lens,
            gru_fp32_matmul=gru_fp32_matmul,
            custom_gru_fn=ops.get("event_gru_recurrence"),
            custom_gru_tb_fn=ops.get("event_gru_tb"),
            custom_gru_fused_fn=ops.get("event_gru_fused"),
            retro_event_pool=cfg.retro_event_pool,
            retro_event_residual=cfg.retro_event_residual,
        )

    # 2. Stem: spatial proj + pos_emb + optional Event-GRU + optional BoardMix + stem.gamma
    res_0 = _compute_stem_r0(
        params,
        cfg,
        tokens_bf16,
        eg_proj,
        tokens_priv_extra_bf16=tokens_priv_extra_bf16,
        tokens_ext_bf16=tokens_ext_bf16,
    )

    # Optional Tier-2 4L/6L/8L+ vertical rollout mega-kernel hook (inference-only fast path)
    rollout_mega = ops.get("rollout_mega_6l")
    if rollout_mega is not None and supports_vertical_vmem_backbone(cfg) and cfg.enable_graph_bias:
        if tap_stage is None:
            return rollout_mega(params, cfg, res_0, edge_idx)
        if _fn_accepts_kwarg(rollout_mega, "tap_stages"):
            enc_r, taps_r = rollout_mega(params, cfg, res_0, edge_idx, tap_stages=(int(tap_stage),))
            return enc_r, taps_r[0]

    # 3. Transformer layers with Block-AttnRes & optional recurrent loop core
    eff_d = cfg.eff_depth
    attnres_kernel = ops.get("attnres") or _block_attnres

    # Vertical 2x2L / 3x2L / 4x2L Training Backbone (5.94x HBM cut, 0 XLU in Attn, FP32 VMEM d_res accum)
    backbone_vert = ops.get("backbone_vert_train") or ops.get("backbone_vert_fn")
    if backbone_vert is not None and supports_vertical_vmem_backbone(cfg) and cfg.enable_graph_bias:
        if tap_stage is None:
            return backbone_vert(params, cfg, res_0)
        if _fn_accepts_kwarg(backbone_vert, "tap_stage"):
            bvt_kw: dict[str, Any] = {"tap_stage": int(tap_stage)}
            if _fn_accepts_kwarg(backbone_vert, "stop_grad_tap_tail"):
                bvt_kw["stop_grad_tap_tail"] = bool(stop_grad_tap_tail)
            return backbone_vert(params, cfg, res_0, **bvt_kw)

    # Wave-5/6 SOL Fused Backbone (3-game [128,128] Dual-Head Attn + Fused AttnRes/RMSNorm/ResAdd)
    use_fused_w56 = (
        cfg.enable_attn_res
        and cfg.enable_graph_bias
        and cfg.rec_loops == 1
        and (not cfg.untie_loop_norms)
        and cfg.attnres_max_sources == MAX_ATTNRES_SOURCES
        and (not cfg.pin_prelude_attnres)
        and (tap_stage is None)
        and eff_d <= 12
        and ("attn3_fused_ar" in ops)
        and ("ffn_fused_ar" in ops)
        and ("pack_games_3" in ops)
        and ("unpack_games_3" in ops)
    )
    if use_fused_w56:
        align_sb = 8 if B >= 24 else (4 if B >= 12 else (2 if B >= 6 else 1))
        res_0_work, n_sb, _ = ops["pack_games_3"](res_0, align_sb)
        res_hist_w56: list[jax.Array] = [res_0_work]
        attn3_ar = ops["attn3_fused_ar"]
        ffn_ar = ops["ffn_fused_ar"]

        for exec_l in range(eff_d):
            pl = cfg.phys_layer_for_exec(exec_l)
            sub_a = 2 * exec_l
            sub_f = 2 * exec_l + 1

            src_slots_a = attnres_source_slots(sub_a, eff_d)
            srcs_a = tuple(res_hist_w56[s] for s in src_slots_a)
            add_skip_a = (sub_a % 4) != 0
            if add_skip_a:
                assert src_slots_a[-1] == sub_a
            res_next_a = attn3_ar(
                srcs_a,
                params[f"attnres.q.{sub_a}"],
                params[f"layers.{pl}.gamma_pre_attn"],
                params[f"layers.{pl}.w_qgkv"],
                params[f"layers.{pl}.gamma_q"],
                params[f"layers.{pl}.gamma_k"],
                params[f"layers.{pl}.b_graph"],
                params[f"layers.{pl}.w_o"],
                H,
                eps,
                add_skip_a,
            )
            res_hist_w56.append(res_next_a)

            src_slots_f = attnres_source_slots(sub_f, eff_d)
            assert src_slots_f[-1] == sub_f
            srcs_f = tuple(res_hist_w56[s] for s in src_slots_f)
            res_next_f = ffn_ar(
                srcs_f,
                params[f"attnres.q.{sub_f}"],
                params[f"layers.{pl}.gamma_pre_ffn"],
                params[f"layers.{pl}.w_gate_up"],
                params[f"layers.{pl}.w_down"],
                eps,
                True,
            )
            res_hist_w56.append(res_next_f)

        sub_fin = 2 * eff_d
        src_slots_fin = attnres_source_slots(sub_fin, eff_d)
        fin_in = attnres_kernel(
            [res_hist_w56[s] for s in src_slots_fin], params[f"attnres.q.{sub_fin}"], eps
        )
        fin_in = ops["unpack_games_3"](fin_in, n_sb, B)
        return _rmsnorm_bf16(fin_in, params["final_norm.gamma"], eps)

    attn_prepacked = ops.get("attn_s39_prepacked")
    use_prepacked = (
        attn_prepacked is not None
        and cfg.enable_graph_bias
        and ("pack_games_6" in ops)
        and ("unpack_games_6" in ops)
    )
    n_sb = 0
    if use_prepacked:
        align_sb = 4 if B >= 24 else (2 if B >= 12 else 1)
        res_0_work, n_sb, _ = ops["pack_games_6"](res_0, align_sb)
    else:
        res_0_work = res_0
    res_hist: list[jax.Array] = [res_0_work]

    # TPU-P0-04: never route enable_graph_bias=False into attn_s39 Pallas kernel (expects non-None b_graph)
    attn_kernel = (
        attn_prepacked
        if use_prepacked
        else (ops.get("attn_s39") if cfg.enable_graph_bias else None)
    )
    ffn_kernel = ops.get("ffn_swiglu")
    max_ar_src = cfg.attnres_max_sources
    pin_ar_pre = cfg.pin_prelude_attnres

    def _attn_delta(
        attn_in: jax.Array,
        *,
        gamma_pre_attn: jax.Array,
        gamma_q: jax.Array,
        gamma_k: jax.Array,
        b_graph: jax.Array | None,
        w_qgkv: jax.Array,
        w_o: jax.Array,
    ) -> jax.Array:
        if attn_kernel is not None:
            return attn_kernel(
                attn_in,
                _bf16(gamma_pre_attn),
                _bf16(w_qgkv),
                _bf16(gamma_q),
                _bf16(gamma_k),
                _bf16(b_graph) if b_graph is not None else None,
                _bf16(w_o),
                H,
                eps,
            )
        ln_attn = _rmsnorm_bf16(attn_in, gamma_pre_attn, eps)
        qgkv = _gemm_bf16(ln_attn, w_qgkv)  # [B, 39, 4W] bf16
        # Contiguous 4-way split [Q, G, K, V]
        q_raw = qgkv[:, :, 0:W].reshape(B, SEQ_LEN, H, HEAD_DIM)
        g_gate = qgkv[:, :, W : 2 * W].reshape(B, SEQ_LEN, H, HEAD_DIM)
        k_raw = qgkv[:, :, 2 * W : 3 * W].reshape(B, SEQ_LEN, H, HEAD_DIM)
        v_val = qgkv[:, :, 3 * W : 4 * W].reshape(B, SEQ_LEN, H, HEAD_DIM)

        gq = gamma_q.reshape(H, HEAD_DIM)
        gk = gamma_k.reshape(H, HEAD_DIM)
        q_n = _rmsnorm_bf16(q_raw, gq, eps)
        k_n = _rmsnorm_bf16(k_raw, gk, eps)

        scores = 0.125 * jnp.einsum("brhd,bchd->bhrc", q_n, k_n, preferred_element_type=jnp.float32)
        if b_graph is not None:
            b_full = _f32(_bf16(b_graph))[:, edge_idx]  # [H, 39, 39]
            scores = scores + b_full[None, :, :, :]

        probs = _bf16(jax.nn.softmax(scores, axis=-1))
        o_raw = jnp.einsum("bhrc,bchd->brhd", probs, v_val, preferred_element_type=jnp.float32)
        attn_gated = _bf16(o_raw * jax.nn.sigmoid(_f32(g_gate))).reshape(B, SEQ_LEN, W)
        return _gemm_bf16(attn_gated, w_o)

    def _ffn_delta(
        ffn_in: jax.Array,
        *,
        gamma_pre_ffn: jax.Array,
        w_gate_up: jax.Array,
        w_down: jax.Array,
    ) -> jax.Array:
        if ffn_kernel is not None:
            return ffn_kernel(
                ffn_in,
                _bf16(gamma_pre_ffn),
                _bf16(w_gate_up),
                _bf16(w_down),
                eps,
            )
        ln_ffn = _rmsnorm_bf16(ffn_in, gamma_pre_ffn, eps)
        ffn_gu = _gemm_bf16(ln_ffn, w_gate_up)  # [B, 39, 2F] bf16
        g_ffn = _f32(ffn_gu[:, :, 0:F])
        u_ffn = _f32(ffn_gu[:, :, F : 2 * F])
        ffn_act = _bf16(jax.nn.silu(g_ffn) * u_ffn)
        return _gemm_bf16(ffn_act, w_down)

    for exec_l in range(eff_d):
        pl = cfg.phys_layer_for_exec(exec_l)
        sub_a = 2 * exec_l
        sub_f = 2 * exec_l + 1

        # Attention Sublayer
        if cfg.enable_attn_res:
            src_slots = attnres_source_slots(
                sub_a, eff_d, max_sources=max_ar_src, pin_prelude=pin_ar_pre
            )
            q_key_a = cfg.attnres_q_key_for_exec(sub_a, params)
            attn_in = attnres_kernel([res_hist[s] for s in src_slots], params[q_key_a], eps)
        else:
            attn_in = res_hist[sub_a]

        loop_key = cfg.loop_emb_key_for_exec(exec_l, params)
        if loop_key is not None:
            attn_in = _bf16(_f32(attn_in) + _f32(_bf16(params[loop_key])[None, None, :]))

        b_graph_param = params[f"layers.{pl}.b_graph"] if cfg.enable_graph_bias else None
        k_gpa = cfg.norm_key_for_exec(exec_l, "gamma_pre_attn")
        k_gq = cfg.norm_key_for_exec(exec_l, "gamma_q")
        k_gk = cfg.norm_key_for_exec(exec_l, "gamma_k")
        k_gpf = cfg.norm_key_for_exec(exec_l, "gamma_pre_ffn")

        delta_attn = _attn_delta(
            attn_in,
            gamma_pre_attn=params[k_gpa],
            gamma_q=params[k_gq],
            gamma_k=params[k_gk],
            b_graph=b_graph_param,
            w_qgkv=params[f"layers.{pl}.w_qgkv"],
            w_o=params[f"layers.{pl}.w_o"],
        )

        if cfg.enable_attn_res and (sub_a % 4 == 0):
            res_next_a = delta_attn  # Fresh block start — NO residual add!
        else:
            res_next_a = _bf16(_f32(res_hist[sub_a]) + _f32(delta_attn))
        res_hist.append(res_next_a)

        # FFN Sublayer
        if cfg.enable_attn_res:
            src_slots_f = attnres_source_slots(
                sub_f, eff_d, max_sources=max_ar_src, pin_prelude=pin_ar_pre
            )
            q_key_f = cfg.attnres_q_key_for_exec(sub_f, params)
            ffn_in = attnres_kernel([res_hist[s] for s in src_slots_f], params[q_key_f], eps)
        else:
            ffn_in = res_hist[sub_f]

        delta_ffn = _ffn_delta(
            ffn_in,
            gamma_pre_ffn=params[k_gpf],
            w_gate_up=params[f"layers.{pl}.w_gate_up"],
            w_down=params[f"layers.{pl}.w_down"],
        )

        res_next_f = _bf16(_f32(res_hist[sub_f]) + _f32(delta_ffn))
        res_hist.append(res_next_f)

    # 4. Final Block-AttnRes Pull + final_norm
    sub_fin = 2 * eff_d
    if cfg.enable_attn_res:
        src_slots_fin = attnres_source_slots(
            sub_fin, eff_d, max_sources=max_ar_src, pin_prelude=pin_ar_pre
        )
        q_key_fin = cfg.attnres_q_key_for_exec(sub_fin, params)
        fin_in = attnres_kernel([res_hist[s] for s in src_slots_fin], params[q_key_fin], eps)
    else:
        fin_in = res_hist[sub_fin]

    if use_prepacked:
        fin_in = ops["unpack_games_6"](fin_in, n_sb, B)

    enc = _rmsnorm_bf16(fin_in, params["final_norm.gamma"], eps)
    if tap_stage is not None:
        tap_stage_i = int(tap_stage)
        tap_slot = 4 * (tap_stage_i + 1)
        if tap_stage_i < 0 or tap_slot >= len(res_hist):
            raise ValueError(
                f"tap_stage={tap_stage} out of range for eff_depth={eff_d} "
                f"(tap_slot={tap_slot}, len(res_hist)={len(res_hist)})"
            )
        if tap_slot == 2 * eff_d:
            return enc, enc

        coda_start_exec = (
            cfg.rec_core_start + cfg.rec_loops * cfg.rec_core_len
            if (cfg.rec_core_len > 0 and cfg.rec_loops > 1)
            else eff_d
        )
        tap_exec_end = 2 * (tap_stage_i + 1)
        if coda_start_exec < eff_d and tap_exec_end > coda_start_exec:
            raise ValueError(
                f"tap_stage={tap_stage} (tap_exec_end={tap_exec_end}) exceeds "
                f"coda_start_exec={coda_start_exec}"
            )
        tap_eff_d = tap_exec_end + (eff_d - coda_start_exec)

        def _sg_tail(arr: jax.Array) -> jax.Array:
            return lax.stop_gradient(arr) if stop_grad_tap_tail else arr

        tap_hist: list[jax.Array] = list(res_hist[: tap_slot + 1])
        for j, exec_l in enumerate(range(coda_start_exec, eff_d)):
            pl = cfg.phys_layer_for_exec(exec_l)
            v_l = tap_exec_end + j
            v_sub_a = 2 * v_l
            v_sub_f = 2 * v_l + 1

            if cfg.enable_attn_res:
                src_slots_ta = attnres_source_slots(
                    v_sub_a, tap_eff_d, max_sources=max_ar_src, pin_prelude=pin_ar_pre
                )
                q_key_ta = cfg.attnres_q_key_for_exec(2 * exec_l, params)
                attn_in_t = attnres_kernel(
                    [tap_hist[s] for s in src_slots_ta], _sg_tail(params[q_key_ta]), eps
                )
            else:
                attn_in_t = tap_hist[v_sub_a]

            b_graph_t = _sg_tail(params[f"layers.{pl}.b_graph"]) if cfg.enable_graph_bias else None
            gpa_t = _sg_tail(params[cfg.norm_key_for_exec(exec_l, "gamma_pre_attn")])
            wqgkv_t = _sg_tail(params[f"layers.{pl}.w_qgkv"])
            gq_t = _sg_tail(params[cfg.norm_key_for_exec(exec_l, "gamma_q")])
            gk_t = _sg_tail(params[cfg.norm_key_for_exec(exec_l, "gamma_k")])
            wo_t = _sg_tail(params[f"layers.{pl}.w_o"])

            delta_attn_t = _attn_delta(
                attn_in_t,
                gamma_pre_attn=gpa_t,
                gamma_q=gq_t,
                gamma_k=gk_t,
                b_graph=b_graph_t,
                w_qgkv=wqgkv_t,
                w_o=wo_t,
            )

            if cfg.enable_attn_res and (v_sub_a % 4 == 0):
                res_next_ta = delta_attn_t
            else:
                res_next_ta = _bf16(_f32(tap_hist[v_sub_a]) + _f32(delta_attn_t))
            tap_hist.append(res_next_ta)

            if cfg.enable_attn_res:
                src_slots_tf = attnres_source_slots(
                    v_sub_f, tap_eff_d, max_sources=max_ar_src, pin_prelude=pin_ar_pre
                )
                q_key_tf = cfg.attnres_q_key_for_exec(2 * exec_l + 1, params)
                ffn_in_t = attnres_kernel(
                    [tap_hist[s] for s in src_slots_tf], _sg_tail(params[q_key_tf]), eps
                )
            else:
                ffn_in_t = tap_hist[v_sub_f]

            gpf_t = _sg_tail(params[cfg.norm_key_for_exec(exec_l, "gamma_pre_ffn")])
            wgu_t = _sg_tail(params[f"layers.{pl}.w_gate_up"])
            wdn_t = _sg_tail(params[f"layers.{pl}.w_down"])

            delta_ffn_t = _ffn_delta(ffn_in_t, gamma_pre_ffn=gpf_t, w_gate_up=wgu_t, w_down=wdn_t)

            res_next_tf = _bf16(_f32(tap_hist[v_sub_f]) + _f32(delta_ffn_t))
            tap_hist.append(res_next_tf)

        v_sub_fin = 2 * tap_eff_d
        if cfg.enable_attn_res:
            src_slots_tfin = attnres_source_slots(
                v_sub_fin, tap_eff_d, max_sources=max_ar_src, pin_prelude=pin_ar_pre
            )
            q_key_tfin = cfg.attnres_q_key_for_exec(2 * eff_d, params)
            fin_in_t = attnres_kernel(
                [tap_hist[s] for s in src_slots_tfin], _sg_tail(params[q_key_tfin]), eps
            )
        else:
            fin_in_t = tap_hist[v_sub_fin]

        if use_prepacked:
            fin_in_t = ops["unpack_games_6"](fin_in_t, n_sb, B)

        tap_out = _rmsnorm_bf16(fin_in_t, _sg_tail(params["final_norm.gamma"]), eps)
        return enc, tap_out
    return enc
