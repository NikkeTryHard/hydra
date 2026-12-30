"""Candidate cross-attention, policy head, and XLA fallback head stages."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ..epsilon_vmem import eps_cand_cross_attn_pallas
from .encoder import (
    _bf16_split_axis,
    _choose_batch_chunk,
    _embed_and_project,
    _gather_1d_vpu,
    _linear,
    _rmsnorm,
    _sum_split_last,
    _sum_split_mid,
)
from .weights import (
    _CAND_CHUNK_MAX_NT,
    _EMB_FIELD_OH_C,
    _EMB_SPEC_C,
    _FLG_C_SLICES,
    EPS_ATTN_DIM,
    EPS_CAND_CODES,
    EPS_FIXED,
    EPS_GATE_KINDS,
    EPS_HEAD_DIM,
    EPS_HEADS,
    EPS_HIDDEN,
    EpsilonPrismParams,
)


def _cand_cross_attn_chunk(
    q_flat_c: jax.Array,
    k_fixed_c: jax.Array,
    v_fixed_c: jax.Array,
    safe_tc_c: jax.Array,
    code_k_3d: jax.Array,
    code_v_3d: jax.Array,
    *,
    code_splits: int,
    attn_prec: lax.Precision,
) -> jax.Array:
    """Gather-free factorized candidate cross-attention for one batch chunk `[B_c, T, 128]`.

    Exploits exact linearity to eliminate `[B_c, T, 39, 128]` HBM materialization and 5D split
    reductions completely:
      1. `q_ck = q @ code_k^T` (`[N_c, 8, 109]`) contracts `D=16` before `tc` indexing.
      2. `qk_code = q_ck @ tc_oh^T` (`[B_c, T, 8, 39]`) via single-pass split-BF16 MXU dot.
      3. `w_tc = cand_w @ tc_oh` (`[N_c, 8, 109]`) contracts `K=39` before `code_v` projection.
      4. `v_code_out = w_tc @ code_v` (`[B_c, 8, T, 16]`) runs as 8 dense MXU GEMMs.
    """
    bsz_c, t_max, _ = q_flat_c.shape
    n_c = bsz_c * t_max
    q_c = (q_flat_c * jnp.float32(0.25)).reshape(bsz_c, t_max, EPS_HEADS, EPS_HEAD_DIM)

    qk_fixed = lax.dot_general(
        q_c,
        k_fixed_c,
        dimension_numbers=(((3,), (3,)), ((0, 2), (0, 2))),
        precision=attn_prec,
    ).swapaxes(1, 2)

    q_ck = lax.dot_general(
        q_c.reshape(n_c, EPS_HEADS, EPS_HEAD_DIM),
        code_k_3d,
        dimension_numbers=(((2,), (2,)), ((1,), (1,))),
        precision=attn_prec,
    ).swapaxes(0, 1)

    tc_oh = jax.nn.one_hot(
        safe_tc_c.reshape(n_c, EPS_FIXED),
        EPS_CAND_CODES,
        dtype=jnp.bfloat16,
    )

    q_ck_sp = _bf16_split_axis(q_ck, code_splits, axis=1)
    qk_code_sp = lax.dot_general(
        q_ck_sp,
        tc_oh,
        dimension_numbers=(((2,), (2,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )
    qk_code = (
        _sum_split_mid(qk_code_sp, EPS_HEADS, code_splits) if code_splits > 1 else qk_code_sp
    ).reshape(bsz_c, t_max, EPS_HEADS, EPS_FIXED)

    cand_w = jax.nn.softmax(qk_fixed + qk_code, axis=-1)

    v_fixed_out = lax.dot_general(
        cand_w.swapaxes(1, 2),
        v_fixed_c,
        dimension_numbers=(((3,), (1,)), ((0, 1), (0, 2))),
        precision=attn_prec,
    )

    w_sp = _bf16_split_axis(cand_w.reshape(n_c, EPS_HEADS, EPS_FIXED), code_splits, axis=1)
    w_tc_sp = lax.dot_general(
        w_sp,
        tc_oh,
        dimension_numbers=(((2,), (1,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )
    w_tc = _sum_split_mid(w_tc_sp, EPS_HEADS, code_splits) if code_splits > 1 else w_tc_sp

    v_code_out = (
        lax.dot_general(
            w_tc,
            code_v_3d,
            dimension_numbers=(((2,), (0,)), ((1,), (1,))),
            precision=attn_prec,
        )
        .reshape(EPS_HEADS, bsz_c, t_max, EPS_HEAD_DIM)
        .swapaxes(0, 1)
    )

    return (v_fixed_out + v_code_out).swapaxes(1, 2).reshape(bsz_c, t_max, EPS_ATTN_DIM)


def _cand_cross_attn(
    q_flat: jax.Array,
    k_fixed: jax.Array,
    v_fixed: jax.Array,
    safe_tc: jax.Array,
    cand_code_k: jax.Array,
    cand_code_v: jax.Array,
    *,
    code_splits: int,
    attn_prec: lax.Precision,
) -> jax.Array:
    """Memory-bounded gather-free factorized candidate cross-attention over `[B, T, 128]`."""
    bsz, t_max, _ = q_flat.shape
    code_k_3d = cand_code_k.reshape(EPS_CAND_CODES, EPS_HEADS, EPS_HEAD_DIM)
    code_v_3d = cand_code_v.reshape(EPS_CAND_CODES, EPS_HEADS, EPS_HEAD_DIM)
    chunk = _choose_batch_chunk(bsz, t_max, _CAND_CHUNK_MAX_NT)
    if chunk >= bsz:
        return _cand_cross_attn_chunk(
            q_flat,
            k_fixed,
            v_fixed,
            safe_tc,
            code_k_3d,
            code_v_3d,
            code_splits=code_splits,
            attn_prec=attn_prec,
        )

    n_full = bsz // chunk
    n_main = n_full * chunk
    q_chunks = q_flat[:n_main].reshape(n_full, chunk, t_max, EPS_ATTN_DIM)
    k_chunks = k_fixed[:n_main].reshape(n_full, chunk, EPS_FIXED, EPS_HEADS, EPS_HEAD_DIM)
    v_chunks = v_fixed[:n_main].reshape(n_full, chunk, EPS_FIXED, EPS_HEADS, EPS_HEAD_DIM)
    tc_chunks = safe_tc[:n_main].reshape(n_full, chunk, t_max, EPS_FIXED)

    def _scan_body(
        _carry: None,
        xs: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[None, jax.Array]:
        qc, kc, vc, tcc = xs
        return None, _cand_cross_attn_chunk(
            qc,
            kc,
            vc,
            tcc,
            code_k_3d,
            code_v_3d,
            code_splits=code_splits,
            attn_prec=attn_prec,
        )

    _, out_chunks = lax.scan(_scan_body, None, (q_chunks, k_chunks, v_chunks, tc_chunks))
    out_main = out_chunks.reshape(n_main, t_max, EPS_ATTN_DIM)
    if n_main == bsz:
        return out_main
    out_rem = _cand_cross_attn_chunk(
        q_flat[n_main:],
        k_fixed[n_main:],
        v_fixed[n_main:],
        safe_tc[n_main:],
        code_k_3d,
        code_v_3d,
        code_splits=code_splits,
        attn_prec=attn_prec,
    )
    return jnp.concatenate([out_main, out_rem], axis=0)


def candidate_layer_and_discard_xla(
    params: EpsilonPrismParams,
    states: jax.Array,
    trans_cat: jax.Array,
    trans_scalar: jax.Array,
    trans_code: jax.Array,
    discard_exact: jax.Array,
    *,
    bsz: int,
    s_len: int,
    t_max: int,
    use_bf16: bool,
    gemm_prec: lax.Precision,
    head_prec: lax.Precision,
    code_splits: int,
    run_pallas: bool,
    interpret: bool,
) -> tuple[jax.Array, jax.Array]:
    # 5. CandidateLayer ([B, T, 256] cross-attending to 39 fixed states)
    cand_start = _embed_and_project(
        trans_cat,
        _EMB_SPEC_C,
        _EMB_FIELD_OH_C,
        _FLG_C_SLICES,
        (trans_scalar, discard_exact),
        params.cand_tab,
        params.cand_proj_w,
        params.cand_proj_b,
        use_bf16=use_bf16,
        gemm_prec=gemm_prec,
        code_splits=code_splits,
    )

    # Project the 34 tile states once before one-hot selection (zero gather, zero mask, fewer FLOPs).
    tid = jnp.where(trans_cat[:, :, 3] > 0, trans_cat[:, :, 3], trans_cat[:, :, 1])
    tile_states_proj = _linear(
        states[:, 5:EPS_FIXED, :],
        params.cand_tile_entry_w,
        None,
        use_bf16=use_bf16,
        gemm_prec=gemm_prec,
    )
    tid_oh = jax.nn.one_hot(tid - 1, 34, dtype=jnp.bfloat16)  # zero outside 1..34
    if use_bf16:
        tile_sel = lax.dot_general(
            tid_oh,
            tile_states_proj.astype(jnp.bfloat16),
            dimension_numbers=(((2,), (1,)), ((0,), (0,))),
            preferred_element_type=jnp.float32,
        )
    else:
        tsp_sp = _bf16_split_axis(tile_states_proj, code_splits, axis=-1)
        tile_sel_sp = lax.dot_general(
            tid_oh,
            tsp_sp,
            dimension_numbers=(((2,), (1,)), ((0,), (0,))),
            preferred_element_type=jnp.float32,
        )
        tile_sel = (
            _sum_split_last(tile_sel_sp, EPS_HIDDEN, code_splits)
            if code_splits > 1
            else tile_sel_sp
        )
    cand_start = cand_start + tile_sel

    cq_norm = _rmsnorm(cand_start, params.cand_qnorm)
    q_cand_flat = _linear(
        cq_norm, params.cand_q_w, params.cand_q_b, use_bf16=use_bf16, gemm_prec=gemm_prec
    )
    kv_fixed = _linear(
        states, params.cand_kv_w, params.cand_kv_b, use_bf16=use_bf16, gemm_prec=gemm_prec
    )
    k_fixed = kv_fixed[:, :, :128].reshape(bsz, EPS_FIXED, EPS_HEADS, EPS_HEAD_DIM)
    v_fixed = kv_fixed[:, :, 128:256].reshape(bsz, EPS_FIXED, EPS_HEADS, EPS_HEAD_DIM)

    safe_tc = jnp.clip(trans_code, 0, EPS_CAND_CODES - 1)
    if run_pallas:
        cand_attn = eps_cand_cross_attn_pallas(
            q_cand_flat,
            k_fixed,
            v_fixed,
            safe_tc,
            params.cand_code_k,
            params.cand_code_v,
            code_splits=code_splits,
            attn_prec=gemm_prec,
            interpret=interpret,
        )
    else:
        cand_attn = _cand_cross_attn(
            q_cand_flat,
            k_fixed,
            v_fixed,
            safe_tc,
            params.cand_code_k,
            params.cand_code_v,
            code_splits=code_splits,
            attn_prec=gemm_prec,
        )

    cand_start = cand_start + _linear(
        cand_attn, params.cand_out_w, params.cand_out_b, use_bf16=use_bf16, gemm_prec=gemm_prec
    )
    cf = _rmsnorm(cand_start, params.cand_ffn_norm)
    cf_mid = jax.nn.silu(
        _linear(cf, params.cand_up_w, params.cand_up_b, use_bf16=use_bf16, gemm_prec=gemm_prec)
    )
    cand_z = cand_start + _linear(
        cf_mid, params.cand_down_w, params.cand_down_b, use_bf16=use_bf16, gemm_prec=gemm_prec
    )

    # 6. DiscardValue -> B_val [B, T] (always FP32/TF32 head matching CUDA)
    dv_in = _rmsnorm(cand_z, params.dv_norm)
    dv_u = jax.nn.silu(
        _linear(dv_in, params.dv_hid_w, params.dv_hid_b, use_bf16=False, gemm_prec=head_prec)
    )
    b_val = jnp.sum(dv_u * params.dv_out, axis=-1) + jnp.sum(
        discard_exact * params.dv_exact, axis=-1
    )
    return cand_z, b_val


def value_graph_head_and_scores_xla(
    params: EpsilonPrismParams,
    states: jax.Array,
    cand_z: jax.Array,
    b_val: jax.Array,
    action_col: jax.Array,
    action_exact: jax.Array,
    n_actions: jax.Array,
    prior: jax.Array,
    *,
    bsz: int,
    t_max: int,
    a_max: int,
    head_prec: lax.Precision,
) -> tuple[jax.Array, jax.Array]:
    # 7. ValueGraphHead (prep_gates + g_hid + gate_delta, gather-free, always FP32/TF32 head)
    act_idx = jnp.arange(a_max, dtype=jnp.int32)[None, :]
    act_valid = act_idx < n_actions[:, None]
    role = action_col[:, :, 3]
    rep = action_col[:, :, 5]
    safe_rep = jnp.clip(rep, 0, a_max - 1)

    # bar: temp-0.01 softmax(B) over unique representative DISCARD (role == 0 & rep == ai)
    is_disc_rep = act_valid & (role == 0) & (rep == act_idx)
    disc_t = jnp.clip(action_col[:, :, 1], 0, t_max - 1)
    disc_b = _gather_1d_vpu(b_val, disc_t)
    disc_max = jnp.max(jnp.where(is_disc_rep, disc_b, jnp.float32(-1.0e30)), axis=1, keepdims=True)
    disc_w_un = jnp.where(
        is_disc_rep, jnp.exp((disc_b - disc_max) * jnp.float32(100.0)), jnp.float32(0.0)
    )
    disc_w_sum = jnp.sum(disc_w_un, axis=1, keepdims=True)
    disc_w = jnp.where(
        disc_w_sum > jnp.float32(0.0),
        disc_w_un / jnp.maximum(disc_w_sum, jnp.float32(1.0e-30)),
        jnp.float32(0.0),
    )
    disc_mask = disc_t[:, :, None] == jnp.arange(t_max, dtype=jnp.int32)[None, None, :]
    disc_w_t = jnp.sum(jnp.where(disc_mask, disc_w[:, :, None], jnp.float32(0.0)), axis=1)

    # chosen_v[b, ai]: temp-0.01 softmax(B) over [rep_first_t, rep_first_t + rep_cnt_t)
    rep_first_t = _gather_1d_vpu(action_col[:, :, 1], safe_rep)
    rep_cnt_t = _gather_1d_vpu(action_col[:, :, 2], safe_rep)
    t_idx = jnp.arange(t_max, dtype=jnp.int32)[None, None, :]
    in_span = (t_idx >= rep_first_t[:, :, None]) & (t_idx < (rep_first_t + rep_cnt_t)[:, :, None])
    span_b = b_val[:, None, :]
    span_max = jnp.max(jnp.where(in_span, span_b, jnp.float32(-1.0e30)), axis=-1, keepdims=True)
    span_w_un = jnp.where(
        in_span, jnp.exp((span_b - span_max) * jnp.float32(100.0)), jnp.float32(0.0)
    )
    span_w_sum = jnp.sum(span_w_un, axis=-1, keepdims=True)
    span_w = jnp.where(
        span_w_sum > jnp.float32(0.0),
        span_w_un / jnp.maximum(span_w_sum, jnp.float32(1.0e-30)),
        jnp.float32(0.0),
    )

    # base_norm[b, ai]: RMSNorm(z[base_t]) for RIICHI/CALL/RON (role in {1, 2, 5}), else bar_norm
    base_ai = action_col[:, :, 4]
    base_valid = (base_ai >= 0) & (base_ai < n_actions[:, None])
    safe_base_ai = jnp.clip(base_ai, 0, a_max - 1)
    base_rep = _gather_1d_vpu(rep, safe_base_ai)
    base_rep_valid = base_valid & (base_rep >= 0) & (base_rep < n_actions[:, None])
    safe_base_rep = jnp.clip(base_rep, 0, a_max - 1)
    base_t = jnp.clip(_gather_1d_vpu(action_col[:, :, 1], safe_base_rep), 0, t_max - 1)
    base_t_oh = jnp.where(
        base_rep_valid[:, :, None],
        jax.nn.one_hot(base_t, t_max, dtype=jnp.float32),
        jnp.float32(0.0),
    )

    # Fuse chosen_v, base_z, and bar contractions against shared cand_z [B, T, 256] into 1 GEMM.
    all_cand_w = jnp.concatenate([span_w, base_t_oh, disc_w_t[:, None, :]], axis=1)
    all_cand_z = lax.dot_general(
        all_cand_w,
        cand_z,
        dimension_numbers=(((2,), (1,)), ((0,), (0,))),
        precision=head_prec,
    )
    chosen_v = all_cand_z[:, :a_max, :]
    base_z = all_cand_z[:, a_max : 2 * a_max, :]
    bar = all_cand_z[:, 2 * a_max, :]
    bar_norm = _rmsnorm(bar, params.g_norm)
    ch_norm = _rmsnorm(chosen_v, params.g_norm)
    base_z_norm = _rmsnorm(base_z, params.g_norm)
    use_base_z = (role == 1) | (role == 2) | (role == 5)
    b_norm = jnp.where(use_base_z[:, :, None], base_z_norm, bar_norm[:, None, :])

    st0 = jnp.broadcast_to(states[:, 0:1, :], (bsz, a_max, EPS_HIDDEN))
    is_gate_role = act_valid & (role >= 1) & (role <= 6)
    g_in = jnp.concatenate([ch_norm, b_norm, st0], axis=-1)
    g_in = jnp.where(is_gate_role[:, :, None], g_in, jnp.float32(0.0))
    g_hid = _linear(g_in, params.g_hid_w, params.g_hid_b, use_bf16=False, gemm_prec=head_prec)

    kind = jnp.clip(role - 1, 0, EPS_GATE_KINDS - 1)
    kind_oh = jax.nn.one_hot(kind, EPS_GATE_KINDS, dtype=jnp.float32)  # [B, A, 6]
    # Fuse per-kind exactProjection[kind] @ action_exact (60) + kindOffset[kind] (6) into 1 GEMM.
    ae_k = (action_exact[:, :, None, :] * kind_oh[:, :, :, None]).reshape(
        bsz, a_max, EPS_GATE_KINDS * 10
    )
    aux_in = jnp.concatenate([ae_k, kind_oh], axis=-1)
    aux_w = jnp.concatenate(
        [params.g_exact_proj_t.reshape(EPS_GATE_KINDS * 10, EPS_HIDDEN), params.g_kind_off],
        axis=0,
    )
    g_u = jax.nn.silu(g_hid + jnp.matmul(aux_in, aux_w, precision=head_prec))
    g_out_all = jnp.einsum("bac,kc->bak", g_u, params.g_out, precision=lax.Precision.HIGHEST)
    g_out_sel = jnp.sum(g_out_all * kind_oh, axis=-1)
    g_ex_all = jnp.einsum(
        "bai,ki->bak", action_exact, params.g_exact_out, precision=lax.Precision.HIGHEST
    )
    g_ex_sel = jnp.sum(g_ex_all * kind_oh, axis=-1)
    g_bias_sel = jnp.sum(kind_oh * params.g_out_bias, axis=-1)
    delta_val = jnp.where(
        is_gate_role,
        g_bias_sel + g_out_sel + g_ex_sel,
        jnp.float32(0.0),
    )

    # 8. Compose B/Delta scores + Greedy argmax with exact prior tiebreak
    rep_t0 = jnp.clip(rep_first_t, 0, t_max - 1)
    rep_b = _gather_1d_vpu(b_val, rep_t0)
    base_b = jnp.where(base_rep_valid, _gather_1d_vpu(b_val, base_t), jnp.float32(0.0))

    sc_pass1 = jnp.where(
        role == 0,
        rep_b,
        jnp.where(
            role == 1,
            base_b + delta_val,
            jnp.where((role == 2) | (role == 5), delta_val, jnp.float32(0.0)),
        ),
    )
    is_peak_cand = act_valid & ((role == 0) | (role == 1))
    has_peak = jnp.any(is_peak_cand, axis=1, keepdims=True)
    peak_raw = jnp.max(
        jnp.where(is_peak_cand, sc_pass1, jnp.float32(-1.0e30)), axis=1, keepdims=True
    )
    peak_val = jnp.where(has_peak, peak_raw, jnp.float32(0.0))

    is_turn_gate = (role == 3) | (role == 4) | (role == 6)
    scores_raw = jnp.where(is_turn_gate, peak_val + delta_val, sc_pass1)
    scores = jnp.where(act_valid, scores_raw, jnp.float32(-1.0e30))

    # Lexicographic argmax over (score, prior, -index) matching eps_compose_greedy_kernel
    max_sc = jnp.max(scores, axis=-1, keepdims=True)
    is_tied = act_valid & (scores == max_sc)
    tie_prior = jnp.where(is_tied, prior, jnp.float32(-jnp.inf))
    best_idx = jnp.argmax(tie_prior, axis=-1).astype(jnp.int32)
    return scores, best_idx


def _compose_b_delta_scores(
    role: jax.Array,
    act_valid: jax.Array,
    delta_val: jax.Array,
    rep_b: jax.Array,
    base_b: jax.Array,
    prior: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    sc_pass1 = jnp.where(
        role == 0,
        rep_b,
        jnp.where(
            role == 1,
            base_b + delta_val,
            jnp.where((role == 2) | (role == 5), delta_val, jnp.float32(0.0)),
        ),
    )
    is_peak_cand = act_valid & ((role == 0) | (role == 1))
    has_peak = jnp.any(is_peak_cand, axis=1, keepdims=True)
    peak_raw = jnp.max(
        jnp.where(is_peak_cand, sc_pass1, jnp.float32(-1.0e30)), axis=1, keepdims=True
    )
    peak_val = jnp.where(has_peak, peak_raw, jnp.float32(0.0))
    is_turn_gate = (role == 3) | (role == 4) | (role == 6)
    scores_raw = jnp.where(is_turn_gate, peak_val + delta_val, sc_pass1)
    scores = jnp.where(act_valid, scores_raw, jnp.float32(-1.0e30))

    max_sc = jnp.max(scores, axis=-1, keepdims=True)
    is_tied = act_valid & (scores == max_sc)
    tie_prior = jnp.where(is_tied, prior, jnp.float32(-jnp.inf))
    best_idx = jnp.argmax(tie_prior, axis=-1).astype(jnp.int32)
    return scores, best_idx


def epsilon_forward_single(
    params: EpsilonPrismParams,
    row_dict: Mapping[str, Any],
    *,
    precision: str = "fp32",
    use_pallas: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Single-row forward pass matching `EpsilonPrismGpuEngine::forward_tokenized_row_sync`.

    Accepts unbatched `EpsilonTokenizedRowView`-shaped arrays (`round_cat [21]`, etc.) and returns
    `(scores [n_actions] float32, best_idx scalar int32)`.
    """
    from .infer import epsilon_forward_batch

    rc = jnp.asarray(row_dict["round_cat"], dtype=jnp.int32)
    rs = jnp.asarray(row_dict["round_scalar"], dtype=jnp.float32).reshape(1, 1)
    sc = jnp.asarray(row_dict["seat_cat"], dtype=jnp.int32).reshape(1, 4, 21)
    ss = jnp.asarray(row_dict["seat_scalar"], dtype=jnp.float32).reshape(1, 4, 2)
    tc = jnp.asarray(row_dict["tile_cat"], dtype=jnp.int32).reshape(1, 34, 18)

    ec_raw = jnp.asarray(row_dict["event_cat"], dtype=jnp.int32)
    ne = int(row_dict["n_events"]) if "n_events" in row_dict else int(ec_raw.shape[0])
    ec = ec_raw.reshape(1, ne, 12) if ne > 0 else jnp.zeros((1, 0, 12), dtype=jnp.int32)
    es = (
        jnp.asarray(row_dict["event_scalar"], dtype=jnp.float32).reshape(1, ne, 1)
        if ne > 0
        else jnp.zeros((1, 0, 1), dtype=jnp.float32)
    )
    seq = EPS_FIXED + ne

    tcat_raw = jnp.asarray(row_dict["trans_cat"], dtype=jnp.int32)
    nt = int(row_dict["n_trans"]) if "n_trans" in row_dict else int(tcat_raw.shape[0])
    tcat = tcat_raw.reshape(1, nt, 18)
    tscl = jnp.asarray(row_dict["trans_scalar"], dtype=jnp.float32).reshape(1, nt, 6)
    tcode = jnp.asarray(row_dict["trans_code"], dtype=jnp.int32).reshape(1, nt, EPS_FIXED)
    dexact = jnp.asarray(row_dict["discard_exact"], dtype=jnp.float32).reshape(1, nt, 8)

    acol_raw = jnp.asarray(row_dict["action_col"], dtype=jnp.int32)
    na = int(row_dict["n_actions"]) if "n_actions" in row_dict else int(acol_raw.shape[0])
    acol = acol_raw.reshape(1, na, 6)
    aexact = jnp.asarray(row_dict["action_exact"], dtype=jnp.float32).reshape(1, na, 10)
    pr = jnp.asarray(row_dict["prior"], dtype=jnp.float32).reshape(1, na)

    batch: dict[str, jax.Array] = {
        "round_cat": rc.reshape(1, 21),
        "round_scalar": rs,
        "seat_cat": sc,
        "seat_scalar": ss,
        "tile_cat": tc,
        "event_cat": ec,
        "event_scalar": es,
        "n_events": jnp.array([ne], dtype=jnp.int32),
        "trans_cat": tcat,
        "trans_scalar": tscl,
        "trans_code": tcode,
        "discard_exact": dexact,
        "n_trans": jnp.array([nt], dtype=jnp.int32),
        "action_col": acol,
        "action_exact": aexact,
        "prior": pr,
        "n_actions": jnp.array([na], dtype=jnp.int32),
    }
    if "rel_attr" in row_dict:
        batch["rel_attr"] = jnp.asarray(row_dict["rel_attr"]).reshape(1, seq, 9)
    else:
        batch["rel_codes"] = jnp.asarray(row_dict["rel_codes"]).reshape(1, seq, seq, 2)
    scores, best_idx = epsilon_forward_batch(
        params, batch, precision=precision, use_pallas=use_pallas
    )
    return scores[0], best_idx[0]
