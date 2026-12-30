from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax import lax

from ..kernels.bnet_s12_block_vmem import bnet_ffn_residual_selremat, bnet_s12_causal_attn
from ..safetensors_io import ParamsDict
from ._core import (
    _COMP70_INC_T_NP,
    _COMP70_K_T_NP,
    _COMP70_SUB14_NP,
    _COMP70_TOTAL_NP,
    _COMP175_INC_T_NP,
    _COMP175_K_T_NP,
    _COMP175_SUB14_FLAT_NP,
    _COMP_VALID_T_NP,
    _SUBSET_MASK_14_NP,
    BNET_BLOCKS,
    BNET_CTX_DIM,
    BNET_FACES37,
    BNET_MAX_COMPS,
    BNET_MAX_REM,
    BNET_ZONES,
    BNetV73Config,
    _bf16,
    _f32,
    _linear_bf16,
    _linear_bf16_f32,
    _masked_log_softmax,
    _masked_softmax_bf16,
    _rmsnorm,
    _rmsnorm_linear_bf16,
    _rmsnorm_linear_bf16_f32,
    _swiglu_bf16,
)


def _ffn_residual(params: ParamsDict, pre: str, x: jax.Array, eps: float) -> jax.Array:
    # P1-01: quantize `ln2_g` to BF16 in forward to match TPU `ffn_selremat` bit-for-bit,
    # using straight-through so FP32 gradients remain unbiased if differentiated.
    g_f = _f32(params[pre + "ln2_g"])
    g_q = g_f + lax.stop_gradient(_f32(_bf16(g_f)) - g_f)
    h2 = _rmsnorm(x, g_q, eps)
    gate, up = jnp.split(_linear_bf16(h2, params[pre + "wup"]), 2, axis=-1)
    act = _swiglu_bf16(gate, up)
    return _bf16(_f32(x) + _linear_bf16_f32(act, params[pre + "wdown"]))


def _transformer_parallel(
    params: ParamsDict, cfg: BNetV73Config, cond_bf16: jax.Array, ctx_in_bf16: jax.Array
) -> jax.Array:
    B, D, H, HD = cond_bf16.shape[0], cfg.d_model, cfg.n_heads, cfg.head_dim
    n_tok = B * BNET_BLOCKS
    scale = 1.0 / math.sqrt(float(HD))
    ctx_p = _linear_bf16(ctx_in_bf16.reshape(n_tok, BNET_CTX_DIM), params["bnet.ctx_proj"]).reshape(
        B, BNET_BLOCKS, D
    )
    # Keep activations in zero-padding 2D `[B*12, D]` (`1.00x` TPU tiling); 3D reshapes for Pallas cancel.
    x_2d = _bf16(
        _f32(cond_bf16)[:, None, :] + _f32(ctx_p) + _f32(_bf16(params["bnet.blk_pos"]))[None, :, :]
    ).reshape(n_tok, D)
    for l in range(cfg.n_layers):
        pre = f"bnet.l{l}."
        qkv_2d = _rmsnorm_linear_bf16(
            x_2d, params[pre + "ln1_g"], params[pre + "wqkv"], cfg.rms_eps
        )
        ctx_2d = bnet_s12_causal_attn(
            qkv_2d.reshape(B, BNET_BLOCKS, 3 * D), n_heads=H, scale=scale
        ).reshape(n_tok, D)
        x_2d = _bf16(_f32(x_2d) + _linear_bf16_f32(ctx_2d, params[pre + "wo"]))
        x_2d = bnet_ffn_residual_selremat(
            x_2d.reshape(B, BNET_BLOCKS, D),
            params[pre + "ln2_g"],
            params[pre + "wup"],
            params[pre + "wdown"],
            eps=cfg.rms_eps,
        ).reshape(n_tok, D)
    out_2d = _rmsnorm_linear_bf16_f32(x_2d, params["bnet.lnf_g"], params["bnet.wout"], cfg.rms_eps)
    return out_2d.reshape(B, BNET_BLOCKS, 16) + _f32(params["bnet.bout"])[None, None, :]


def _transformer_step_kv(
    params: ParamsDict,
    cfg: BNetV73Config,
    step_s: jax.Array,
    cond_bf16: jax.Array,
    ctx_s_bf16: jax.Array,
    kv_k: jax.Array,
    kv_v: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    K, D, H, HD = cond_bf16.shape[0], cfg.d_model, cfg.n_heads, cfg.head_dim
    scale = jnp.float32(1.0 / math.sqrt(float(HD)))
    valid_t = (jnp.arange(BNET_BLOCKS, dtype=jnp.int32) <= step_s)[None, :, None]
    ctx_p = _linear_bf16(ctx_s_bf16, params["bnet.ctx_proj"])
    x = _bf16(_f32(cond_bf16) + _f32(ctx_p) + _f32(_bf16(params["bnet.blk_pos"])[step_s])[None, :])
    for l in range(cfg.n_layers):
        pre = f"bnet.l{l}."
        h = _rmsnorm(x, params[pre + "ln1_g"], cfg.rms_eps)
        qkv = _linear_bf16(h, params[pre + "wqkv"]).reshape(K, 3, H, HD)
        # Mirror `_transformer_parallel` precision and K-minor layout (`[H, T, HD, K]`).
        qkv_kminor = jnp.transpose(qkv, (1, 2, 3, 0))
        q_hdk, k_hdk, v_hdk = qkv_kminor[0], qkv_kminor[1], qkv_kminor[2]
        kv_k = kv_k.at[l, :, step_s, :, :].set(k_hdk)
        kv_v = kv_v.at[l, :, step_s, :, :].set(v_hdk)
        scores_hkt = lax.dot_general(
            q_hdk,
            kv_k[l],
            dimension_numbers=(((1,), (2,)), ((0, 2), (0, 3))),
            preferred_element_type=jnp.float32,
        )
        scores = jnp.transpose(scores_hkt, (0, 2, 1)) * scale
        probs_bf = _masked_softmax_bf16(scores, valid_t, axis=1)
        attn_hkd = lax.dot_general(
            probs_bf,
            kv_v[l],
            dimension_numbers=(((1,), (1,)), ((0, 2), (0, 3))),
            preferred_element_type=jnp.float32,
        )
        attn = _bf16(jnp.transpose(attn_hkd, (1, 0, 2)).reshape(K, D))
        x = _ffn_residual(
            params, pre, _bf16(_f32(x) + _linear_bf16_f32(attn, params[pre + "wo"])), cfg.rms_eps
        )
    xf = _rmsnorm(x, params["bnet.lnf_g"], cfg.rms_eps)
    return (
        _linear_bf16_f32(xf, params["bnet.wout"]) + _f32(params["bnet.bout"])[None, :],
        kv_k,
        kv_v,
    )


def _compute_future_supply_14(col_sums: jax.Array, forbid_4x37: jax.Array | None) -> jax.Array:
    B = col_sums.shape[0]
    sub14 = jnp.asarray(_SUBSET_MASK_14_NP, dtype=jnp.int32)
    if forbid_4x37 is None:
        can_take = jnp.ones((B, BNET_FACES37, 14), dtype=jnp.int32)
    else:
        allowed = (~jnp.asarray(forbid_4x37, dtype=jnp.bool_)).astype(jnp.int32)
        can_take = (jnp.einsum("bzf,mz->bfm", allowed, sub14) > 0).astype(jnp.int32)
    sup = col_sums[:, :, None] * can_take
    return jnp.cumsum(sup[:, ::-1, :], axis=1)[:, ::-1, :] - sup


def _analytical_log_comb_20n(rem_4n: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return `(log_comb_safe [20, N] f32, k_le_rem [4, 5, N] bool)` with ZERO gathers."""
    r_c = jnp.clip(rem_4n, 0, BNET_MAX_REM).astype(jnp.float32)
    k0 = jnp.zeros_like(r_c)
    k1 = jnp.log(jnp.maximum(r_c, jnp.float32(1.0)))
    c2 = r_c * (r_c - jnp.float32(1.0)) * jnp.float32(0.5)
    k2 = jnp.log(jnp.maximum(c2, jnp.float32(1.0)))
    c3_num = r_c * (r_c - jnp.float32(1.0)) * (r_c - jnp.float32(2.0))
    k3 = jnp.log(jnp.maximum(c3_num, jnp.float32(1.0))) - jnp.float32(math.log(6.0))
    c2b = (r_c - jnp.float32(2.0)) * (r_c - jnp.float32(3.0)) * jnp.float32(0.5)
    k4 = k2 + jnp.log(jnp.maximum(c2b, jnp.float32(1.0))) - jnp.float32(math.log(6.0))
    lc_4x5xn = jnp.stack([k0, k1, k2, k3, k4], axis=1)
    k_vals = jnp.arange(5, dtype=jnp.int32)[None, :, None]
    k_le_rem = k_vals <= rem_4n[:, None, :]
    lc_safe = jnp.where(k_le_rem, lc_4x5xn, jnp.float32(0.0)).reshape(
        BNET_ZONES * 5, rem_4n.shape[1]
    )
    return lc_safe, k_le_rem


def _target_log_comb_n(rem_4n: jax.Array, tgt_4n: jax.Array) -> jax.Array:
    """Exact `sum_z log_comb(clip(rem_z, 0, 136), tgt_z)` for `[4, N]` with ZERO gathers."""
    lc_20n, _ = _analytical_log_comb_20n(rem_4n)
    lc_4x5xn = lc_20n.reshape(BNET_ZONES, 5, rem_4n.shape[1])
    t_oh = jax.nn.one_hot(tgt_4n, 5, axis=1, dtype=jnp.float32)
    return jnp.sum(lc_4x5xn * t_oh, axis=(0, 1))


def _face_log_z_70_impl(
    logits_4n: jax.Array, rem_4n: jax.Array, c_n: jax.Array
) -> tuple[jax.Array, jax.Array]:
    lc_20n, k_le_rem = _analytical_log_comb_20n(rem_4n)
    inv_20n = (~k_le_rem).reshape(BNET_ZONES * 5, rem_4n.shape[1]).astype(jnp.bfloat16)
    inc70_f32 = jnp.asarray(_COMP70_INC_T_NP, dtype=jnp.float32)
    inc70_bf16 = jnp.asarray(_COMP70_INC_T_NP, dtype=jnp.bfloat16)
    k70_f32 = jnp.asarray(_COMP70_K_T_NP, dtype=jnp.float32)

    lc70 = lax.dot_general(
        inc70_f32,
        lc_20n,
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
        precision=lax.Precision.HIGHEST,
    )
    dot70 = lax.dot_general(
        k70_f32,
        logits_4n,
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
        precision=lax.Precision.HIGHEST,
    )
    inv70 = lax.dot_general(
        inc70_bf16, inv_20n, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )
    c_clamped = jnp.clip(c_n, 0, 4)
    c_match70 = c_clamped[None, :] == jnp.asarray(_COMP70_TOTAL_NP, dtype=jnp.int32)[:, None]
    ok70 = c_match70 & (inv70 < jnp.float32(0.5))

    log_w70 = lc70 + dot70
    safe_lw = jnp.where(ok70, log_w70, jnp.float32(-1.0e30))
    mx = jnp.max(safe_lw, axis=0, keepdims=True)
    exp_v = jnp.where(
        ok70, jnp.exp(jnp.where(ok70, log_w70 - mx, jnp.float32(-1.0e30))), jnp.float32(0.0)
    )
    sum_exp = jnp.maximum(jnp.sum(exp_v, axis=0, keepdims=True), jnp.float32(1.0e-30))
    log_z = (mx + jnp.log(sum_exp))[0]
    probs70 = exp_v / sum_exp
    expected_k = lax.dot_general(
        k70_f32,
        probs70,
        (((0,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
        precision=lax.Precision.HIGHEST,
    )
    return log_z, expected_k


@jax.custom_vjp
def _face_log_z_70(logits_4n: jax.Array, rem_4n: jax.Array, c_n: jax.Array) -> jax.Array:
    """Exact Fisher-hypergeometric `log Z [N]` via 70-comp MXU matmul; saves only `[4, N]`."""
    log_z, _ = _face_log_z_70_impl(logits_4n, rem_4n, c_n)
    return log_z


def _face_log_z_70_fwd(
    logits_4n: jax.Array, rem_4n: jax.Array, c_n: jax.Array
) -> tuple[jax.Array, jax.Array]:
    return _face_log_z_70_impl(logits_4n, rem_4n, c_n)


def _face_log_z_70_bwd(expected_k: jax.Array, g_log_z: jax.Array) -> tuple[jax.Array, None, None]:
    return expected_k * g_log_z[None, :], None, None


_face_log_z_70.defvjp(_face_log_z_70_fwd, _face_log_z_70_bwd)


def _face_target_log_probs_70(
    logits_4x37: jax.Array,
    rem_4x37: jax.Array,
    c_37: jax.Array,
    tgt_4x37: jax.Array,
    forb_4x37: jax.Array | None,
    fut_sup_37x14: jax.Array | None,
) -> tuple[jax.Array, jax.Array]:
    """Zero-gather exact target face log-probs `[B, 37]` and valid mask `[B, 37]`."""
    B = c_37.shape[0]
    N = BNET_FACES37 * B
    # Keep B minor-most (`N = 37 * B`) for 1.00x TPU tiling and lane-parallel VPU reductions.
    logits_4n = jnp.transpose(logits_4x37, (1, 2, 0)).reshape(BNET_ZONES, N)
    rem_4n = jnp.transpose(rem_4x37, (1, 2, 0)).reshape(BNET_ZONES, N)
    c_n = jnp.transpose(c_37, (1, 0)).reshape(N)
    tgt_4n = jnp.transpose(jnp.clip(tgt_4x37, 0, 4), (1, 2, 0)).reshape(BNET_ZONES, N)
    c_clamped = jnp.clip(c_n, 0, 4)

    targ_lc = lax.stop_gradient(_target_log_comb_n(rem_4n, tgt_4n))
    targ_dot = jnp.sum(tgt_4n.astype(jnp.float32) * logits_4n, axis=0)
    targ_base_ok = (jnp.sum(tgt_4n, axis=0) == c_clamped) & jnp.all(tgt_4n <= rem_4n, axis=0)

    if forb_4x37 is None or fut_sup_37x14 is None:
        log_z = _face_log_z_70(logits_4n, rem_4n, c_n)
        targ_ok = targ_base_ok
    else:
        lc_20n, k_le_rem = _analytical_log_comb_20n(rem_4n)
        inv_20n = (~k_le_rem).reshape(BNET_ZONES * 5, N).astype(jnp.bfloat16)
        inc70_f32 = jnp.asarray(_COMP70_INC_T_NP, dtype=jnp.float32)
        inc70_bf16 = jnp.asarray(_COMP70_INC_T_NP, dtype=jnp.bfloat16)
        k70_f32 = jnp.asarray(_COMP70_K_T_NP, dtype=jnp.float32)
        lc70 = lax.dot_general(
            inc70_f32,
            lax.stop_gradient(lc_20n),
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
            precision=lax.Precision.HIGHEST,
        )
        dot70 = lax.dot_general(
            k70_f32,
            logits_4n,
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
            precision=lax.Precision.HIGHEST,
        )
        inv70 = lax.dot_general(
            inc70_bf16, inv_20n, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )
        c_match70 = c_clamped[None, :] == jnp.asarray(_COMP70_TOTAL_NP, dtype=jnp.int32)[:, None]
        base_ok70 = c_match70 & (inv70 < jnp.float32(0.5))

        forb_4n = jnp.transpose(forb_4x37, (1, 2, 0)).reshape(BNET_ZONES, N)
        fut_14n = jnp.transpose(fut_sup_37x14, (2, 1, 0)).reshape(14, N)
        k_pos = jnp.arange(5, dtype=jnp.int32)[None, :, None] > 0
        forb_inv_20n = (forb_4n[:, None, :] & k_pos).reshape(BNET_ZONES * 5, N).astype(jnp.bfloat16)
        forb_ok70 = lax.dot_general(
            inc70_bf16,
            forb_inv_20n,
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ) < jnp.float32(0.5)
        sub14_f32 = jnp.asarray(_SUBSET_MASK_14_NP, dtype=jnp.float32)
        rem_sub14 = lax.dot_general(
            sub14_f32,
            rem_4n.astype(jnp.float32),
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
            precision=lax.Precision.HIGHEST,
        )
        deficit14 = rem_sub14 - fut_14n.astype(jnp.float32)
        comp70_sub14 = jnp.asarray(_COMP70_SUB14_NP, dtype=jnp.float32)[:, :, None]
        hall_ok70 = jnp.all(deficit14[None, :, :] <= comp70_sub14 + jnp.float32(0.25), axis=1)
        strict_ok70 = base_ok70 & forb_ok70 & hall_ok70
        any_strict = jnp.any(strict_ok70, axis=0)
        ok70 = jnp.where(any_strict[None, :], strict_ok70, base_ok70)

        log_w70 = lc70 + dot70
        safe_lw = jnp.where(ok70, log_w70, jnp.float32(-1.0e30))
        mx = jnp.max(safe_lw, axis=0, keepdims=True)
        exp_v = jnp.where(
            ok70, jnp.exp(jnp.where(ok70, log_w70 - mx, jnp.float32(-1.0e30))), jnp.float32(0.0)
        )
        log_z = (
            mx + jnp.log(jnp.maximum(jnp.sum(exp_v, axis=0, keepdims=True), jnp.float32(1.0e-30)))
        )[0]

        targ_forb_ok = jnp.all((tgt_4n == 0) | (~forb_4n), axis=0)
        targ_sub14 = lax.dot_general(
            sub14_f32,
            tgt_4n.astype(jnp.float32),
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
            precision=lax.Precision.HIGHEST,
        )
        targ_hall_ok = jnp.all(deficit14 <= targ_sub14 + jnp.float32(0.25), axis=0)
        targ_strict_ok = targ_base_ok & targ_forb_ok & targ_hall_ok
        targ_ok = jnp.where(any_strict, targ_strict_ok, targ_base_ok)

    targ_lp = (targ_lc + targ_dot) - log_z
    return (
        targ_lp.reshape(BNET_FACES37, B).T,
        targ_ok.reshape(BNET_FACES37, B).T,
    )


def _face_composition_log_probs(
    logits4: jax.Array,
    rem4: jax.Array,
    copies: jax.Array,
    forbid4: jax.Array | None,
    fut_supply14: jax.Array | None,
) -> tuple[jax.Array, jax.Array]:
    """Zero-gather exact Fisher-hypergeometric log-probs `[..., 35]` and valid mask `[..., 35]`."""
    lead_shape = copies.shape
    n_lead = len(lead_shape)
    if n_lead == 0:
        lp, ok = _face_composition_log_probs(
            logits4[None, :],
            rem4[None, :],
            copies[None],
            None if forbid4 is None else forbid4[None, :],
            None if fut_supply14 is None else fut_supply14[None, :],
        )
        return lp[0], ok[0]

    N = math.prod(lead_shape)
    perm_lead = tuple(range(1, n_lead)) + (0,)
    bminor_shape = lead_shape[1:] + (lead_shape[0],)
    inv_perm = (n_lead,) + perm_lead

    logits_4n = jnp.transpose(logits4, inv_perm).reshape(BNET_ZONES, N)
    rem_4n = jnp.transpose(rem4, inv_perm).reshape(BNET_ZONES, N)
    c_n = jnp.transpose(copies, perm_lead).reshape(N)

    lc_20n, k_le_rem = _analytical_log_comb_20n(rem_4n)
    inv_20n = (~k_le_rem).reshape(BNET_ZONES * 5, N).astype(jnp.bfloat16)
    inc175_f32 = jnp.asarray(_COMP175_INC_T_NP, dtype=jnp.float32)
    inc175_bf16 = jnp.asarray(_COMP175_INC_T_NP, dtype=jnp.bfloat16)
    k175_f32 = jnp.asarray(_COMP175_K_T_NP, dtype=jnp.float32)

    lc_5x35xn = lax.dot_general(
        inc175_f32,
        lax.stop_gradient(lc_20n),
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
        precision=lax.Precision.HIGHEST,
    ).reshape(5, BNET_MAX_COMPS, N)
    dot_5x35xn = lax.dot_general(
        k175_f32,
        logits_4n,
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
        precision=lax.Precision.HIGHEST,
    ).reshape(5, BNET_MAX_COMPS, N)
    inv_5x35xn = lax.dot_general(
        inc175_bf16, inv_20n, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    ).reshape(5, BNET_MAX_COMPS, N)

    c_clamped = jnp.clip(c_n, 0, 4)
    c_oh_f32 = jax.nn.one_hot(c_clamped, 5, axis=0, dtype=jnp.float32)
    c_oh_bf16 = c_oh_f32.astype(jnp.bfloat16)

    log_w_35n = jnp.sum((lc_5x35xn + dot_5x35xn) * c_oh_f32[:, None, :], axis=0)
    inv_35n = jnp.sum(inv_5x35xn * c_oh_f32[:, None, :], axis=0)
    valid_c_35n = lax.dot_general(
        jnp.asarray(_COMP_VALID_T_NP, dtype=jnp.bfloat16),
        c_oh_bf16,
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    ) > jnp.float32(0.5)
    base_ok_35n = valid_c_35n & (inv_35n < jnp.float32(0.5))

    if forbid4 is not None and fut_supply14 is not None:
        forb_4n = jnp.transpose(forbid4, inv_perm).reshape(BNET_ZONES, N)
        fut_14n = jnp.transpose(fut_supply14, inv_perm).reshape(14, N)
        k_pos = jnp.arange(5, dtype=jnp.int32)[None, :, None] > 0
        forb_inv_20n = (forb_4n[:, None, :] & k_pos).reshape(BNET_ZONES * 5, N).astype(jnp.bfloat16)
        forb_inv_5x35xn = lax.dot_general(
            inc175_bf16, forb_inv_20n, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        ).reshape(5, BNET_MAX_COMPS, N)
        forb_ok_35n = jnp.sum(forb_inv_5x35xn * c_oh_f32[:, None, :], axis=0) < jnp.float32(0.5)

        sub14_f32 = jnp.asarray(_SUBSET_MASK_14_NP, dtype=jnp.float32)
        rem_sub14 = lax.dot_general(
            sub14_f32,
            rem_4n.astype(jnp.float32),
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
            precision=lax.Precision.HIGHEST,
        )
        deficit14 = rem_sub14 - fut_14n.astype(jnp.float32)
        comp_sub14_35x14xn = lax.dot_general(
            jnp.asarray(_COMP175_SUB14_FLAT_NP, dtype=jnp.bfloat16),
            c_oh_bf16,
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).reshape(BNET_MAX_COMPS, 14, N)
        hall_ok_35n = jnp.all(
            deficit14[None, :, :] <= comp_sub14_35x14xn + jnp.float32(0.25), axis=1
        )
        strict_ok_35n = base_ok_35n & forb_ok_35n & hall_ok_35n
        ok_35n = jnp.where(
            jnp.any(strict_ok_35n, axis=0, keepdims=True), strict_ok_35n, base_ok_35n
        )
    else:
        ok_35n = base_ok_35n

    lp_35n = _masked_log_softmax(log_w_35n, ok_35n, axis=0)
    lp_out = jnp.transpose(lp_35n.reshape((BNET_MAX_COMPS,) + bminor_shape), inv_perm)
    ok_out = jnp.transpose(ok_35n.reshape((BNET_MAX_COMPS,) + bminor_shape), inv_perm)
    return lp_out, ok_out
