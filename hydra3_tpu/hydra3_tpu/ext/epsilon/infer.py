"""Batched/single Epsilon-Prism inference dispatch and JIT entrypoints."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ..epsilon_vmem import (
    eps_cand_dv_fused_pallas,
    eps_encoder0_fused_pallas,
    eps_encoder1_fused_pallas,
    eps_pack_2d_spec,
    eps_state_embed_pallas,
    eps_value_graph_head_pallas,
)
from .encoder import encode_states_xla
from .policy_head import (
    _compose_b_delta_scores,
    candidate_layer_and_discard_xla,
    value_graph_head_and_scores_xla,
)
from .weights import (
    EPS_FIXED,
    EpsilonPrismParams,
    _is_tpu_target,
    _resolve_precision,
)

_JIT_CACHE: dict[
    tuple[str, bool | None],
    Callable[[EpsilonPrismParams, Mapping[str, jax.Array]], tuple[jax.Array, jax.Array]],
] = {}


def _forward_2d_packed(
    params: EpsilonPrismParams,
    batch: Mapping[str, Any],
    *,
    use_pallas: bool | None,
    use_bf16: bool,
    gemm_prec: lax.Precision,
    head_prec: lax.Precision,
    interpret: bool,
) -> tuple[jax.Array, jax.Array]:
    eps_i32_2d = jnp.asarray(batch["eps_i32_2d"], dtype=jnp.int32)
    if use_pallas is False or (
        use_pallas is None and (not interpret) and (not _is_tpu_target(eps_i32_2d))
    ):
        raise ValueError(
            "epsilon_forward_batch: 2D-packed `eps_i32_2d` input requires Pallas "
            "(use_pallas=True); pass an unpacked dict or flat batch when use_pallas=False"
        )
    eps_f32_2d = jnp.asarray(batch["eps_f32_2d"], dtype=jnp.float32)
    eps_i16_2d = jnp.asarray(batch["eps_i16_2d"], dtype=jnp.int16)
    bsz = int(batch["bsz"])
    e_max = int(batch["max_ev"])
    t_max = int(batch["max_tr"])
    a_max = int(batch["max_act"])
    sp = eps_pack_2d_spec(bsz, e_max, t_max, a_max)
    s_len = int(sp["s_len"])
    b_pad = int(sp["b_pad"])
    n_b256 = int(sp["n_b256"])

    def _sl(arr: jax.Array, spec_entry: tuple[int, int, tuple[int, ...]]) -> jax.Array:
        r0, r1, shp = spec_entry
        if r1 == r0:
            return jnp.zeros(shp, dtype=arr.dtype)
        return arr[r0:r1, :].reshape(shp)

    gp_cat_256 = _sl(eps_i32_2d, sp["i32_slices"]["gp_cat"])
    t_cat_256 = _sl(eps_i32_2d, sp["i32_slices"]["t_cat"])
    e_cat_256 = _sl(eps_i32_2d, sp["i32_slices"]["e_cat"])
    tc_st = _sl(eps_i32_2d, sp["i32_slices"]["tc_st"])
    cand_cat_st = _sl(eps_i32_2d, sp["i32_slices"]["cand_cat_st"])
    ac_4g = _sl(eps_i32_2d, sp["i32_slices"]["ac_4g"])
    meta_i32 = _sl(eps_i32_2d, sp["i32_slices"]["meta"])
    n_events_pad = meta_i32[0:n_b256, :].reshape(-1)[:b_pad]
    n_actions_pad = meta_i32[n_b256 : 2 * n_b256, :].reshape(-1)[:b_pad]

    scl_256 = _sl(eps_f32_2d, sp["f32_slices"]["scl_st"])
    cand_cont_st = _sl(eps_f32_2d, sp["f32_slices"]["cand_cont_st"])
    ae_4g = _sl(eps_f32_2d, sp["f32_slices"]["ae_4g"])
    ra_i16_256 = _sl(eps_i16_2d, sp["i16_slices"]["ra_i16"])

    h0_t, attr_16 = eps_state_embed_pallas(
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        n_events_pad,
        None,
        tab_g=params.tab_g,
        proj_g_w=params.proj_g_w,
        proj_g_b=params.proj_g_b,
        tab_p=params.tab_p,
        proj_p_w=params.proj_p_w,
        proj_p_b=params.proj_p_b,
        tab_t=params.tab_t,
        proj_t_w=params.proj_t_w,
        proj_t_b=params.proj_t_b,
        tab_e=params.tab_e,
        proj_e_w=params.proj_e_w,
        proj_e_b=params.proj_e_b,
        use_bf16=use_bf16,
        gemm_prec=gemm_prec,
        interpret=interpret,
        packed_inputs=(gp_cat_256, t_cat_256, e_cat_256, scl_256, ra_i16_256),
        bsz_override=bsz,
        e_max_override=e_max,
    )
    h1_t = eps_encoder0_fused_pallas(
        h0_t,
        attr_16,
        s_len,
        attn_norm=params.enc0_attn_norm,
        qkv_w=params.enc0_qkv_w,
        qkv_b=params.enc0_qkv_b,
        rel_table=params.enc0_rel,
        out_w=params.enc0_out_w,
        out_b=params.enc0_out_b,
        ffn_norm=params.enc0_ffn_norm,
        up_w=params.enc0_up_w,
        up_b=params.enc0_up_b,
        down_w=params.enc0_down_w,
        down_b=params.enc0_down_b,
        use_bf16=use_bf16,
        gemm_prec=gemm_prec,
        interpret=interpret,
    )
    kv_4g, tile_proj_4g, st0_pad = eps_encoder1_fused_pallas(
        h1_t,
        attr_16,
        s_len,
        attn_norm=params.enc1_attn_norm,
        qkv_w=params.enc1_qkv_w,
        qkv_b=params.enc1_qkv_b,
        rel_table=params.enc1_rel,
        out_w=params.enc1_out_w,
        out_b=params.enc1_out_b,
        ffn_norm=params.enc1_ffn_norm,
        up_w=params.enc1_up_w,
        up_b=params.enc1_up_b,
        down_w=params.enc1_down_w,
        down_b=params.enc1_down_b,
        final_gain=params.final_gain,
        cand_kv_w=params.cand_kv_w,
        cand_kv_b=params.cand_kv_b,
        cand_tile_entry_w=params.cand_tile_entry_w,
        use_bf16=use_bf16,
        gemm_prec=gemm_prec,
        interpret=interpret,
    )
    cand_z_st, b_val_st = eps_cand_dv_fused_pallas(
        kv_4g,
        tile_proj_4g,
        None,
        None,
        None,
        None,
        cand_tab=params.cand_tab,
        cand_proj_w=params.cand_proj_w,
        cand_proj_b=params.cand_proj_b,
        cand_qnorm=params.cand_qnorm,
        cand_q_w=params.cand_q_w,
        cand_q_b=params.cand_q_b,
        cand_code_k=params.cand_code_k,
        cand_code_v=params.cand_code_v,
        cand_out_w=params.cand_out_w,
        cand_out_b=params.cand_out_b,
        cand_ffn_norm=params.cand_ffn_norm,
        cand_up_w=params.cand_up_w,
        cand_up_b=params.cand_up_b,
        cand_down_w=params.cand_down_w,
        cand_down_b=params.cand_down_b,
        dv_norm=params.dv_norm,
        dv_hid_w=params.dv_hid_w,
        dv_hid_b=params.dv_hid_b,
        dv_out=params.dv_out,
        dv_exact=params.dv_exact,
        use_bf16=use_bf16,
        gemm_prec=gemm_prec,
        head_prec=head_prec,
        interpret=interpret,
        packed_inputs=(tc_st, cand_cat_st, cand_cont_st),
        bsz_override=bsz,
        t_max_override=t_max,
    )
    delta_val, rep_b, base_b, _base_rep_valid = eps_value_graph_head_pallas(
        cand_z_st,
        b_val_st,
        st0_pad,
        None,
        None,
        n_actions_pad,
        t_max=t_max,
        g_norm=params.g_norm,
        g_hid_w=params.g_hid_w,
        g_hid_b=params.g_hid_b,
        g_kind_off=params.g_kind_off,
        g_exact_proj_t=params.g_exact_proj_t,
        g_out=params.g_out,
        g_out_bias=params.g_out_bias,
        g_exact_out=params.g_exact_out,
        head_prec=head_prec,
        interpret=interpret,
        packed_inputs=(ac_4g, ae_4g),
        bsz_override=bsz,
        a_max_override=a_max,
    )
    n_actions_b = n_actions_pad[:bsz]
    role = ac_4g[:, :, 3, :].reshape(b_pad, 64)[:bsz, :a_max]
    prior = ae_4g[:, :, 10, :].reshape(b_pad, 64)[:bsz, :a_max]
    act_idx = jnp.arange(a_max, dtype=jnp.int32)[None, :]
    act_valid = act_idx < n_actions_b[:, None]
    return _compose_b_delta_scores(role, act_valid, delta_val, rep_b, base_b, prior)


def _forward_pallas_full(
    params: EpsilonPrismParams,
    round_cat: jax.Array,
    round_scalar: jax.Array,
    seat_cat: jax.Array,
    seat_scalar: jax.Array,
    tile_cat: jax.Array,
    event_cat: jax.Array,
    event_scalar: jax.Array,
    rel_attr: jax.Array | None,
    n_events: jax.Array,
    trans_cat: jax.Array,
    trans_scalar: jax.Array,
    trans_code: jax.Array,
    discard_exact: jax.Array,
    action_col: jax.Array,
    action_exact: jax.Array,
    prior: jax.Array,
    n_actions: jax.Array,
    *,
    bsz: int,
    e_max: int,
    s_len: int,
    t_max: int,
    a_max: int,
    use_bf16: bool,
    gemm_prec: lax.Precision,
    head_prec: lax.Precision,
    interpret: bool,
) -> tuple[jax.Array, jax.Array]:
    h0_t, attr_16 = eps_state_embed_pallas(
        round_cat,
        round_scalar,
        seat_cat,
        seat_scalar,
        tile_cat,
        event_cat,
        event_scalar,
        n_events,
        rel_attr,
        tab_g=params.tab_g,
        proj_g_w=params.proj_g_w,
        proj_g_b=params.proj_g_b,
        tab_p=params.tab_p,
        proj_p_w=params.proj_p_w,
        proj_p_b=params.proj_p_b,
        tab_t=params.tab_t,
        proj_t_w=params.proj_t_w,
        proj_t_b=params.proj_t_b,
        tab_e=params.tab_e,
        proj_e_w=params.proj_e_w,
        proj_e_b=params.proj_e_b,
        use_bf16=use_bf16,
        gemm_prec=gemm_prec,
        interpret=interpret,
    )
    h1_t = eps_encoder0_fused_pallas(
        h0_t,
        attr_16,
        s_len,
        attn_norm=params.enc0_attn_norm,
        qkv_w=params.enc0_qkv_w,
        qkv_b=params.enc0_qkv_b,
        rel_table=params.enc0_rel,
        out_w=params.enc0_out_w,
        out_b=params.enc0_out_b,
        ffn_norm=params.enc0_ffn_norm,
        up_w=params.enc0_up_w,
        up_b=params.enc0_up_b,
        down_w=params.enc0_down_w,
        down_b=params.enc0_down_b,
        use_bf16=use_bf16,
        gemm_prec=gemm_prec,
        interpret=interpret,
    )
    kv_4g, tile_proj_4g, st0_pad = eps_encoder1_fused_pallas(
        h1_t,
        attr_16,
        s_len,
        attn_norm=params.enc1_attn_norm,
        qkv_w=params.enc1_qkv_w,
        qkv_b=params.enc1_qkv_b,
        rel_table=params.enc1_rel,
        out_w=params.enc1_out_w,
        out_b=params.enc1_out_b,
        ffn_norm=params.enc1_ffn_norm,
        up_w=params.enc1_up_w,
        up_b=params.enc1_up_b,
        down_w=params.enc1_down_w,
        down_b=params.enc1_down_b,
        final_gain=params.final_gain,
        cand_kv_w=params.cand_kv_w,
        cand_kv_b=params.cand_kv_b,
        cand_tile_entry_w=params.cand_tile_entry_w,
        use_bf16=use_bf16,
        gemm_prec=gemm_prec,
        interpret=interpret,
    )
    cand_z_st, b_val_st = eps_cand_dv_fused_pallas(
        kv_4g,
        tile_proj_4g,
        trans_cat,
        trans_scalar,
        discard_exact,
        trans_code,
        cand_tab=params.cand_tab,
        cand_proj_w=params.cand_proj_w,
        cand_proj_b=params.cand_proj_b,
        cand_qnorm=params.cand_qnorm,
        cand_q_w=params.cand_q_w,
        cand_q_b=params.cand_q_b,
        cand_code_k=params.cand_code_k,
        cand_code_v=params.cand_code_v,
        cand_out_w=params.cand_out_w,
        cand_out_b=params.cand_out_b,
        cand_ffn_norm=params.cand_ffn_norm,
        cand_up_w=params.cand_up_w,
        cand_up_b=params.cand_up_b,
        cand_down_w=params.cand_down_w,
        cand_down_b=params.cand_down_b,
        dv_norm=params.dv_norm,
        dv_hid_w=params.dv_hid_w,
        dv_hid_b=params.dv_hid_b,
        dv_out=params.dv_out,
        dv_exact=params.dv_exact,
        use_bf16=use_bf16,
        gemm_prec=gemm_prec,
        head_prec=head_prec,
        interpret=interpret,
    )
    delta_val, rep_b, base_b, _base_rep_valid = eps_value_graph_head_pallas(
        cand_z_st,
        b_val_st,
        st0_pad,
        action_col,
        action_exact,
        n_actions,
        t_max=t_max,
        g_norm=params.g_norm,
        g_hid_w=params.g_hid_w,
        g_hid_b=params.g_hid_b,
        g_kind_off=params.g_kind_off,
        g_exact_proj_t=params.g_exact_proj_t,
        g_out=params.g_out,
        g_out_bias=params.g_out_bias,
        g_exact_out=params.g_exact_out,
        head_prec=head_prec,
        interpret=interpret,
    )
    act_idx = jnp.arange(a_max, dtype=jnp.int32)[None, :]
    act_valid = act_idx < n_actions[:, None]
    role = action_col[:, :, 3]
    return _compose_b_delta_scores(role, act_valid, delta_val, rep_b, base_b, prior)


def epsilon_forward_batch(
    params: EpsilonPrismParams,
    batch: Mapping[str, Any],
    *,
    precision: str = "tf32",
    use_pallas: bool | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Batched zero-recompile Epsilon-Prism v760 forward pass over `[B, ...]`.

    Accepts:
      - Zero-copy 2D-packed `T(8,128)`-native contract (`eps_i32_2d`, `eps_f32_2d`, `eps_i16_2d`
        built via `eps_pack_2d_spec` / `pack_eps_dict_to_2d` — 0 `T(1024)->T(8,128)` reshapes), OR
      - Compact 18-key dict with `rel_attr [B, S, 9]` int16 (or legacy `rel_codes [B, S, S, 2]`).
    Auto-dispatches VMEM Pallas kernels on TPU when `use_pallas=None` (or explicitly via
    `use_pallas=True/False`).

    Returns `(scores, best_idx)` where:
      - `scores`: `[B, max_act]` float32 with `-1e30` on illegal/padded slots (`ai >= n_actions`)
      - `best_idx`: `[B]` int32 greedy argmax with exact `prior` tiebreak.
    """
    use_bf16, gemm_prec, head_prec, code_splits = _resolve_precision(precision)

    if "eps_i32_2d" in batch:
        return _forward_2d_packed(
            params,
            batch,
            use_pallas=use_pallas,
            use_bf16=use_bf16,
            gemm_prec=gemm_prec,
            head_prec=head_prec,
            interpret=interpret,
        )

    round_cat = jnp.asarray(batch["round_cat"], dtype=jnp.int32)
    round_scalar = jnp.asarray(batch["round_scalar"], dtype=jnp.float32)
    seat_cat = jnp.asarray(batch["seat_cat"], dtype=jnp.int32)
    seat_scalar = jnp.asarray(batch["seat_scalar"], dtype=jnp.float32)
    tile_cat = jnp.asarray(batch["tile_cat"], dtype=jnp.int32)
    event_cat = jnp.asarray(batch["event_cat"], dtype=jnp.int32)
    event_scalar = jnp.asarray(batch["event_scalar"], dtype=jnp.float32)
    rel_attr = jnp.asarray(batch["rel_attr"]) if "rel_attr" in batch else None
    rel_codes = None if rel_attr is not None else jnp.asarray(batch["rel_codes"])
    n_events = jnp.asarray(batch["n_events"], dtype=jnp.int32)
    trans_cat = jnp.asarray(batch["trans_cat"], dtype=jnp.int32)
    trans_scalar = jnp.asarray(batch["trans_scalar"], dtype=jnp.float32)
    trans_code = jnp.asarray(batch["trans_code"], dtype=jnp.int32)
    discard_exact = jnp.asarray(batch["discard_exact"], dtype=jnp.float32)
    action_col = jnp.asarray(batch["action_col"], dtype=jnp.int32)
    action_exact = jnp.asarray(batch["action_exact"], dtype=jnp.float32)
    prior = jnp.asarray(batch["prior"], dtype=jnp.float32)
    n_actions = jnp.asarray(batch["n_actions"], dtype=jnp.int32)

    run_pallas = _is_tpu_target(round_cat) if use_pallas is None else bool(use_pallas)

    bsz = round_cat.shape[0]
    e_max = event_cat.shape[1]
    s_len = EPS_FIXED + e_max
    t_max = trans_cat.shape[1]
    a_max = action_col.shape[1]

    # SOL-Pass-10 full 5-kernel zero-copy VMEM Pallas pipeline (covers 100% of live TPU buckets:
    # rel_attr present, 0 <= E <= 128, T <= 128, A <= 63). Eliminates s32[B,S,9] VMEM evicts,
    # 16 MB XLA flag-concat bloat, and in-HBM trans_code clip.
    if run_pallas and rel_attr is not None and e_max <= 128 and t_max <= 128 and a_max <= 63:
        return _forward_pallas_full(
            params,
            round_cat,
            round_scalar,
            seat_cat,
            seat_scalar,
            tile_cat,
            event_cat,
            event_scalar,
            rel_attr,
            n_events,
            trans_cat,
            trans_scalar,
            trans_code,
            discard_exact,
            action_col,
            action_exact,
            prior,
            n_actions,
            bsz=bsz,
            e_max=e_max,
            s_len=s_len,
            t_max=t_max,
            a_max=a_max,
            use_bf16=use_bf16,
            gemm_prec=gemm_prec,
            head_prec=head_prec,
            interpret=interpret,
        )

    states = encode_states_xla(
        params,
        round_cat,
        round_scalar,
        seat_cat,
        seat_scalar,
        tile_cat,
        event_cat,
        event_scalar,
        rel_attr,
        rel_codes,
        n_events,
        bsz=bsz,
        e_max=e_max,
        s_len=s_len,
        use_bf16=use_bf16,
        gemm_prec=gemm_prec,
        code_splits=code_splits,
        run_pallas=run_pallas,
        interpret=interpret,
    )
    cand_z, b_val = candidate_layer_and_discard_xla(
        params,
        states,
        trans_cat,
        trans_scalar,
        trans_code,
        discard_exact,
        bsz=bsz,
        s_len=s_len,
        t_max=t_max,
        use_bf16=use_bf16,
        gemm_prec=gemm_prec,
        head_prec=head_prec,
        code_splits=code_splits,
        run_pallas=run_pallas,
        interpret=interpret,
    )
    return value_graph_head_and_scores_xla(
        params,
        states,
        cand_z,
        b_val,
        action_col,
        action_exact,
        n_actions,
        prior,
        bsz=bsz,
        t_max=t_max,
        a_max=a_max,
        head_prec=head_prec,
    )


def get_epsilon_forward_jit(
    *,
    precision: str = "tf32",
    use_pallas: bool | None = None,
) -> Callable[[EpsilonPrismParams, Mapping[str, jax.Array]], tuple[jax.Array, jax.Array]]:
    """Return a cached `jax.jit`-compiled batched forward callable for a fixed precision."""
    key = precision.lower().strip()
    _ = _resolve_precision(key)
    cache_key = (key, use_pallas)
    fn = _JIT_CACHE.get(cache_key)
    if fn is None:
        fn = jax.jit(lambda p, b: epsilon_forward_batch(p, b, precision=key, use_pallas=use_pallas))
        _JIT_CACHE[cache_key] = fn
    return fn


# Compatibility aliases for Ext-Slice 4 (`eval_ext_tpu.py`) dispatcher lookup
epsilon_prism_forward = epsilon_forward_batch
