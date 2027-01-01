"""Cautious / Clean AdamW tensor, packed, hybrid updates, and AdamW-phase step."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ..config import V72ModelConfig, V72RlConfig
from ..safetensors_io import ParamsDict
from .grad_utils import (
    OptState,
    _is_zero_grad_wd_gated_key,
    _simbav2_row_l2_proj,
    apply_l2_init_decay,
    param_allows_wd,
)

_ADAMW_PACK_MAX_ELEMS: int = 4096


def _cautious_adamw_tensor(
    w: jax.Array,
    g: jax.Array,
    m: jax.Array,
    v: jax.Array,
    *,
    lr: jax.Array,
    wd: float,
    beta1: float,
    beta2: float,
    eps: float,
    bc1_inv: jax.Array,
    bc2_inv: jax.Array,
    skip_nf: jax.Array | None = None,
    cautious_mask: bool = False,
    cautious_wd: bool = False,
    gate_wd_on_nonzero_grad: bool = False,
    wd_lr: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Clean decoupled AdamW (default) with optional Cautious mask/WD (128-element warp groups).

    Defaults to Clean AdamW (`cautious_mask=False, cautious_wd=False`, `beta2=0.95`) because
    Cautious-AdamW cuts RL EffSNR by -43.8% at post-VR-2 SNR and shrinks WD 2.64x-1667x.
    """
    wf = w.astype(jnp.float32)
    gf = g.astype(jnp.float32)
    mf = m.astype(jnp.float32)
    vf = v.astype(jnp.float32)
    m_new = beta1 * mf + (1.0 - beta1) * gf
    v_new = beta2 * vf + (1.0 - beta2) * (gf * gf)
    m_hat = m_new * bc1_inv
    v_hat = v_new * bc2_inv
    u_raw = m_hat / (jnp.sqrt(v_hat) + eps)

    if cautious_mask:
        # Warp-local 128-element 1/mean(mask) rescaling capped at 4.0
        n = int(wf.size)
        pad = (-n) % 128
        mask_flat = ((m_hat * gf) > 0.0).reshape(-1).astype(jnp.float32)
        valid_flat = jnp.ones((n,), dtype=jnp.float32)
        if pad > 0:
            mask_flat = jnp.pad(mask_flat, (0, pad))
            valid_flat = jnp.pad(valid_flat, (0, pad))
        mask_grp = mask_flat.reshape(-1, 128)
        valid_grp = valid_flat.reshape(-1, 128)
        grp_act = jnp.sum(mask_grp, axis=-1, keepdims=True)
        grp_valid = jnp.sum(valid_grp, axis=-1, keepdims=True)
        phi = jnp.minimum(4.0, grp_valid / jnp.maximum(grp_act, 1.0))
        phi_flat = jnp.broadcast_to(phi, mask_grp.shape).reshape(-1)[:n].reshape(wf.shape)
        u = jnp.where((m_hat * gf) > 0.0, phi_flat * u_raw, 0.0)
    else:
        u = u_raw

    if wd > 0.0:
        eff_wd_lr = lr if wd_lr is None else wd_lr
        if gate_wd_on_nonzero_grad:
            has_grad = jnp.any(gf != 0.0)
            wd_cond = (has_grad & ((u * wf) > 0.0)) if cautious_wd else has_grad
            wd_term = jnp.where(wd_cond, eff_wd_lr * wd * wf, 0.0)
        else:
            wd_term = (
                jnp.where((u * wf) > 0.0, eff_wd_lr * wd * wf, 0.0)
                if cautious_wd
                else (eff_wd_lr * wd * wf)
            )
    else:
        wd_term = 0.0
    w_new = wf - lr * u - wd_term
    if skip_nf is not None:
        return (
            jnp.where(skip_nf, wf, w_new).astype(w.dtype),
            jnp.where(skip_nf, mf, m_new),
            jnp.where(skip_nf, vf, v_new),
        )
    return w_new.astype(w.dtype), m_new, v_new


def _cautious_adamw_packed(
    params: ParamsDict,
    grads: ParamsDict,
    adam_m: ParamsDict,
    adam_v: ParamsDict,
    keys: list[str],
    *,
    lr: jax.Array,
    wd: float,
    beta1: float,
    beta2: float,
    eps: float,
    bc1_inv: jax.Array,
    bc2_inv: jax.Array,
    skip_nf: jax.Array | None = None,
    cautious_mask: bool = False,
    cautious_wd: bool = False,
    key_lr_mults: dict[str, float | jax.Array] | None = None,
) -> tuple[ParamsDict, ParamsDict, ParamsDict]:
    """Pack tiny (<4096-elem) AdamW tensors into ONE 128-lane 2D buffer `[G, 128]` (100% bit-exact!).

    Pads each tiny tensor to a multiple of 128 and computes directly in `[n_grp, 128]` 2D shape
    so every 128-element warp-local rescaling group matches per-tensor `_cautious_adamw_tensor`
    bit-for-bit with native 128-lane TPU VPU tiling and zero minor-dim padding blowup.
    """
    if not keys:
        return {}, {}, {}

    has_dynamic_mult = bool(
        key_lr_mults and any(isinstance(key_lr_mults.get(k, 1.0), jax.Array) for k in keys)
    )
    has_lr_mult = has_dynamic_mult or bool(
        key_lr_mults and any(abs(float(key_lr_mults.get(k, 1.0)) - 1.0) > 1.0e-7 for k in keys)
    )
    has_gated_wd = (wd > 0.0) and any(
        _is_zero_grad_wd_gated_key(k) and param_allows_wd(k) for k in keys
    )
    w_parts: list[jax.Array] = []
    g_parts: list[jax.Array] = []
    m_parts: list[jax.Array] = []
    v_parts: list[jax.Array] = []
    grp_valid_parts: list[np.ndarray] = []
    wd_mask_parts: list[np.ndarray] = []
    wd_mask_jax_parts: list[jax.Array] = []
    lr_mult_np_parts: list[np.ndarray] = []
    lr_mult_jax_parts: list[jax.Array] = []
    meta: list[tuple[str, int, int, tuple[int, ...], jnp.dtype]] = []
    offset = 0

    for k in keys:
        w = params[k]
        n = int(w.size)
        pad = (-n) % 128
        n_pad = n + pad
        n_grp_k = n_pad // 128
        meta.append((k, offset, n, w.shape, w.dtype))
        offset += n_pad

        wf = w.astype(jnp.float32).reshape(n)
        gf = grads[k].astype(jnp.float32).reshape(n)
        mf = adam_m[k].astype(jnp.float32).reshape(n)
        vf = adam_v[k].astype(jnp.float32).reshape(n)
        if pad > 0:
            wf = jnp.pad(wf, (0, pad))
            gf = jnp.pad(gf, (0, pad))
            mf = jnp.pad(mf, (0, pad))
            vf = jnp.pad(vf, (0, pad))
        gv = np.full((n_grp_k,), 128.0, dtype=np.float32)
        if pad > 0:
            gv[-1] = float(128 - pad)
        allow_wd = param_allows_wd(k)
        wm = np.full((n_pad,), allow_wd, dtype=np.bool_)
        if pad > 0:
            wm[n:] = False
        if has_lr_mult and key_lr_mults is not None:
            m_val = key_lr_mults.get(k, 1.0)
            if has_dynamic_mult:
                lr_mult_jax_parts.append(jnp.full((n_pad,), jnp.asarray(m_val, dtype=jnp.float32)))
            else:
                lr_mult_np_parts.append(np.full((n_pad,), float(m_val), dtype=np.float32))
        w_parts.append(wf)
        g_parts.append(gf)
        m_parts.append(mf)
        v_parts.append(vf)
        grp_valid_parts.append(gv)
        if has_gated_wd:
            wm_j = jnp.asarray(wm, dtype=jnp.bool_)
            if allow_wd and _is_zero_grad_wd_gated_key(k):
                wm_j = wm_j & jnp.any(gf != 0.0)
            wd_mask_jax_parts.append(wm_j)
        else:
            wd_mask_parts.append(wm)

    W = jnp.concatenate(w_parts, axis=0).reshape(-1, 128)
    G = jnp.concatenate(g_parts, axis=0).reshape(-1, 128)
    M = jnp.concatenate(m_parts, axis=0).reshape(-1, 128)
    V = jnp.concatenate(v_parts, axis=0).reshape(-1, 128)

    M_new = beta1 * M + (1.0 - beta1) * G
    V_new = beta2 * V + (1.0 - beta2) * (G * G)
    M_hat = M_new * bc1_inv
    V_hat = V_new * bc2_inv
    U_raw = M_hat / (jnp.sqrt(V_hat) + eps)

    if cautious_mask:
        grp_valid = jnp.asarray(np.concatenate(grp_valid_parts, axis=0), dtype=jnp.float32)[:, None]
        # On padded lanes G == 0 => M_hat * G == 0.0 => act_cond is False, matching per-tensor mask_grp!
        act_cond = (M_hat * G) > 0.0
        grp_act = jnp.sum(act_cond.astype(jnp.float32), axis=-1, keepdims=True)
        phi = jnp.minimum(4.0, grp_valid / jnp.maximum(grp_act, 1.0))
        U = jnp.where(act_cond, phi * U_raw, 0.0)
    else:
        U = U_raw

    if has_lr_mult:
        lr_mult_2d = (
            jnp.concatenate(lr_mult_jax_parts, axis=0).reshape(-1, 128)
            if has_dynamic_mult
            else jnp.asarray(np.concatenate(lr_mult_np_parts, axis=0), dtype=jnp.float32).reshape(
                -1, 128
            )
        )
        lr_eff: jax.Array = lr * lr_mult_2d
    else:
        lr_eff = lr
    if wd > 0.0:
        wd_mask = (
            jnp.concatenate(wd_mask_jax_parts, axis=0).reshape(-1, 128)
            if has_gated_wd
            else jnp.asarray(np.concatenate(wd_mask_parts, axis=0), dtype=jnp.bool_).reshape(
                -1, 128
            )
        )
        wd_active = (wd_mask & ((U * W) > 0.0)) if cautious_wd else wd_mask
        wd_term = jnp.where(wd_active, lr * wd * W, 0.0)
    else:
        wd_term = 0.0
    W_new = W - lr_eff * U - wd_term

    if skip_nf is not None:
        W_out = jnp.where(skip_nf, W, W_new).reshape(-1)
        M_out = jnp.where(skip_nf, M, M_new).reshape(-1)
        V_out = jnp.where(skip_nf, V, V_new).reshape(-1)
    else:
        W_out, M_out, V_out = W_new.reshape(-1), M_new.reshape(-1), V_new.reshape(-1)

    out_p: ParamsDict = {}
    out_m: ParamsDict = {}
    out_v: ParamsDict = {}
    for k, off, n, shape, dt in meta:
        out_p[k] = W_out[off : off + n].reshape(shape).astype(dt)
        out_m[k] = M_out[off : off + n].reshape(shape)
        out_v[k] = V_out[off : off + n].reshape(shape)
    return out_p, out_m, out_v


def _cautious_adamw_update(
    params: ParamsDict,
    grads: ParamsDict,
    adam_m: ParamsDict,
    adam_v: ParamsDict,
    keys: list[str],
    *,
    lr: jax.Array,
    wd: float,
    beta1: float,
    beta2: float,
    eps: float,
    bc1_inv: jax.Array,
    bc2_inv: jax.Array,
    skip_nf: jax.Array | None = None,
    cautious_mask: bool = False,
    cautious_wd: bool = False,
    key_lr_mults: dict[str, float | jax.Array] | None = None,
) -> tuple[ParamsDict, ParamsDict, ParamsDict]:
    """Hybrid bit-exact AdamW: native per-leaf on large (>=4096) matrices, packed on tiny (<4096) leaves.

    Keeping large 2D weight matrices native enables in-place donated TPU updates in native T(8,128)
    layout with zero concat/dynamic-update-slice copies and eliminates XLA's 4x fusion cloning and
    1D minor-16 8x padding blowup on full-network Clean AdamW, while packing tiny 1D norms/biases
    (<0.1M params) collapses ~70 tiny HBM launches into one ~105 KB `[G, 128]` vector update.
    """
    if not keys:
        return {}, {}, {}

    large_keys = [k for k in keys if int(params[k].size) >= _ADAMW_PACK_MAX_ELEMS]
    small_keys = [k for k in keys if int(params[k].size) < _ADAMW_PACK_MAX_ELEMS]

    upd_p: ParamsDict = {}
    upd_m: ParamsDict = {}
    upd_v: ParamsDict = {}
    for k in large_keys:
        wd_k = wd if param_allows_wd(k) else 0.0
        m_k: float | jax.Array = key_lr_mults.get(k, 1.0) if key_lr_mults is not None else 1.0
        if isinstance(m_k, jax.Array):
            lr_k = lr * m_k.astype(jnp.float32)
        elif abs(float(m_k) - 1.0) > 1.0e-7:
            lr_k = lr * jnp.float32(m_k)
        else:
            lr_k = lr
        w_o, m_o, v_o = _cautious_adamw_tensor(
            params[k],
            grads[k],
            adam_m[k],
            adam_v[k],
            lr=lr_k,
            wd=wd_k,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            bc1_inv=bc1_inv,
            bc2_inv=bc2_inv,
            skip_nf=skip_nf,
            cautious_mask=cautious_mask,
            cautious_wd=cautious_wd,
            gate_wd_on_nonzero_grad=_is_zero_grad_wd_gated_key(k),
            wd_lr=lr,
        )
        upd_p[k] = w_o
        upd_m[k] = m_o
        upd_v[k] = v_o

    if small_keys:
        sp, sm, sv = _cautious_adamw_packed(
            params,
            grads,
            adam_m,
            adam_v,
            small_keys,
            lr=lr,
            wd=wd,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            bc1_inv=bc1_inv,
            bc2_inv=bc2_inv,
            skip_nf=skip_nf,
            cautious_mask=cautious_mask,
            cautious_wd=cautious_wd,
            key_lr_mults=key_lr_mults,
        )
        upd_p.update(sp)
        upd_m.update(sm)
        upd_v.update(sv)

    out_p = {k: upd_p[k] for k in keys}
    out_m = {k: upd_m[k] for k in keys}
    out_v = {k: upd_v[k] for k in keys}
    return out_p, out_m, out_v


def _run_adamw_phase(
    new_params: ParamsDict,
    new_adam_m: ParamsDict,
    new_adam_v: ParamsDict,
    new_muon_m: ParamsDict,
    base_params: ParamsDict,
    clipped_grads: ParamsDict,
    opt_state: OptState,
    cfg: V72ModelConfig,
    rl_cfg: V72RlConfig,
    *,
    lr: jax.Array,
    region_b_wd: float,
    use_gpa: bool,
    has_nf: jax.Array,
    use_cautious_mask: bool,
    use_cautious_wd: bool,
    all_adam_lr_mults: dict[str, float | jax.Array] | None,
    bc1_inv: jax.Array,
    bc2_inv: jax.Array,
    use_l2_init: bool,
    l2_init_params: ParamsDict | None,
    l2_wd_j: jax.Array | None,
) -> None:
    # Full-network Clean AdamW across BOTH Region A and Region B (zero norm/bias WD, NaN-safe)
    all_keys = list(base_params.keys())
    missing_adam = [
        k for k in all_keys if (k not in opt_state.adam_m) or (k not in opt_state.adam_v)
    ]
    if missing_adam:
        raise ValueError(
            "optimizer_step in AdamW / pion_start_gen warmup phase requires OptState initialized "
            "with use_muon=False or pion_warmup_adam=True "
            f"(missing {len(missing_adam)} keys in adam_m/adam_v, e.g. {missing_adam[:3]})"
        )
    all_p, all_m, all_v = _cautious_adamw_update(
        base_params,
        clipped_grads,
        opt_state.adam_m,
        opt_state.adam_v,
        all_keys,
        lr=lr,
        wd=region_b_wd,
        beta1=rl_cfg.adam_beta1,
        beta2=rl_cfg.adam_beta2,
        eps=rl_cfg.adam_eps,
        bc1_inv=bc1_inv,
        bc2_inv=bc2_inv,
        skip_nf=has_nf,
        cautious_mask=use_cautious_mask,
        cautious_wd=use_cautious_wd,
        key_lr_mults=all_adam_lr_mults,
    )
    new_params.update(all_p)
    if use_l2_init and (l2_init_params is not None) and (l2_wd_j is not None):
        apply_l2_init_decay(
            new_params,
            base_params,
            clipped_grads,
            l2_init_params,
            all_keys,
            lr=lr,
            key_lr_mults=all_adam_lr_mults,
            l2_wd_j=l2_wd_j,
            has_nf=has_nf,
            skip_draw_cv37=True,
        )

    new_adam_m.update(all_m)
    new_adam_v.update(all_v)
    for k, m_old in opt_state.muon_m.items():
        new_muon_m[k] = m_old

    if not use_gpa:
        for sb_key in ("critic.w_sb1", "critic.w_sb2"):
            if sb_key in new_params:
                new_params[sb_key] = jnp.where(
                    has_nf,
                    base_params[sb_key],
                    _simbav2_row_l2_proj(new_params[sb_key], eps=cfg.rms_eps),
                )
