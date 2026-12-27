"""Bit-exact MuonV72 (Region A), Cautious-AdamW (Region B), SimBaV2 L2 proj, EMA & LR schedules.

Matches hydra3_cpp/cuda/v72/runtime/opt_muon_v72.cu, v72_model_params.cu,
v8_opt_muon_cautious.cu, v8_simbav2_hlgauss.cu, and v72_rl_trainer.cu.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from .config import (
    PION_PROMO,
    PION_SUPP,
    POLAR_EXPRESS_5,
    WIRE_VERSION_V73,
    V72ModelConfig,
    V72RlConfig,
)
from .s3_symmetry import project_s3_equiv_grads, project_s3_equiv_params
from .safetensors_io import RETRO_RESIDUAL_KEYS, V73_WIRE_KEYS, ParamsDict, muon_slice_map

_V73_REGION_B_KEYS: tuple[str, ...] = (
    "stem.w_ext",
    "scorer.chi_geom_emb",
    "scorer.w_cand_feat",
    *RETRO_RESIDUAL_KEYS,
)


def v73_new_layer_lr_mult_for_gen(stage_gen: int | None, rl_cfg: V72RlConfig) -> float:
    """Linear warmup decay `v73_new_layer_lr_mult -> 1.0` over `stage_gen in [1..warmup_gens]`."""
    base_mult = float(getattr(rl_cfg, "v73_new_layer_lr_mult", 1.0))
    if abs(base_mult - 1.0) <= 1.0e-7:
        return 1.0
    warmup_g = int(getattr(rl_cfg, "v73_new_layer_warmup_gens", 320))
    if stage_gen is None or warmup_g <= 0:
        return base_mult
    if int(stage_gen) > warmup_g:
        return 1.0
    frac = min(1.0, float(max(0, int(stage_gen) - 1)) / float(max(1, warmup_g)))
    return base_mult + frac * (1.0 - base_mult)


class OptState(NamedTuple):
    """Combined optimizer state for Region-A MuonV72/Pion and Region-B Clean/Cautious-AdamW."""

    step: jax.Array  # scalar int32
    muon_m: ParamsDict  # FP32 momentum buffers for Region-A keys
    adam_m: ParamsDict  # FP32 first moment buffers for Region-B (or full-AdamW) keys
    adam_v: ParamsDict  # FP32 second moment buffers for Region-B (or full-AdamW) keys
    hyperball_r: ParamsDict | None = None  # Per-Region-A-key snapshotted Soft-Hyperball slice radii
    gpa_z: ParamsDict | None = None  # Smooth GPA Actor primal-dual z buffer (None when OFF)


class OptMetrics(NamedTuple):
    """Per-step optimization health metrics (matching CUDA opt_gen_stats)."""

    grad_norm_total: jax.Array
    grad_norm_region_a: jax.Array
    grad_norm_region_b: jax.Array
    nonfinite: jax.Array  # bool scalar


def is_simbav2_row_unit(key: str) -> bool:
    """Return True for SimBaV2 unit-sphere row-normalized weights (strictly exempt from WD & L2-Init)."""
    return key in ("critic.w_sb1", "critic.w_sb2")


def _is_belief_key(key: str) -> bool:
    """Return True for auxiliary belief-head parameters."""
    return key.startswith("belief.")


def _is_zero_grad_wd_gated_key(key: str) -> bool:
    """Return True for head parameters (`belief.*`, `scorer.*`) whose WD/L2-Init gate on nonzero grad.

    Protects frozen belief heads during RL (when b1/b2 weights are 0) and untrained PrivQ
    `scorer.*` weights during Pure-V BC (`q_rk4=0, q_mse=0`, exact 0.0 scorer gradient).
    """
    return key.startswith(("belief.", "scorer."))


def param_allows_wd(key: str) -> bool:
    """Return False for RMSNorm gammas, biases (including readout.b_*), AttnRes queries, recurrent params, scalar gates, SimBaV2 unit-sphere weights, and CUDA-exempt embeddings.

    Note: `readout.w_tile` and `readout.w_glob` return True (normal Region-B AdamW WD), while
    `readout.b_tile` and `readout.b_glob` match `leaf.startswith("b_")` and return False (0 WD).
    """
    if is_simbav2_row_unit(key):
        return False
    if key.startswith(("attnres.q.", "rec.")):
        return False
    if key in (
        "critic.pma_seeds",
        "scorer.null_prim",
        "scorer.null_seat",
        "scorer.edit_red_emb",
    ):
        return False
    leaf = key.rsplit(".", 1)[-1]
    if leaf == "gamma" or leaf.startswith("gamma_"):
        return False
    if leaf == "b" or leaf.startswith("b_"):
        return False
    return leaf not in (
        "dw1_b",
        "dw2_b",
        "gru_bx",
        "gru_bh",
        "retro_alpha",
        "w_censor",
        "b1_bias",
        "alpha_sb1",
        "alpha_sb2",
        "bm_g0",
        "bm_g1",
        "bm_g2",
        "bm_g3",
    )


def region_a_slice_counts(cfg: V72ModelConfig, *, opt_mode: str = "muon") -> dict[str, int]:
    """Return per-Region-A-key slice counts matching exact Pion(2,3)/Pion(3,2) or MuonV72 slicing.

    `readout.*` per-tile readout tensors are strictly excluded from Region A (always Region-B FP32 AdamW).
    """
    slices = {k: v for k, v in muon_slice_map(cfg).items() if not k.startswith("readout.")}
    if str(opt_mode).strip().lower() != "pion":
        return slices
    H = cfg.heads
    out: dict[str, int] = {}
    for k, n_sl in slices.items():
        if k.endswith(".w_qgkv"):
            out[k] = 4 * H
        elif k.endswith(".w_o"):
            out[k] = H
        else:
            out[k] = n_sl
    return out


def _is_smooth_gpa_active(cfg: V72ModelConfig, rl_cfg: V72RlConfig | None) -> bool:
    """Return True iff Smooth GPA is active (Actor-only, both mu_x and mu_y strictly > 0)."""
    if cfg.is_priv_qcritic or rl_cfg is None:
        return False
    mu_x = float(getattr(rl_cfg, "actor_gpa_mu_x", 0.0))
    mu_y = float(getattr(rl_cfg, "actor_gpa_mu_y", 0.0))
    return (mu_x > 0.0) and (mu_y > 0.0)


def resolve_core_muon_lr_mult(
    cfg: V72ModelConfig,
    core_muon_lr_mult: float = 0.0,
) -> float:
    """Resolve tied-core LR multiplier (`0.0` => auto `1/sqrt(rec_loops)` when looped, else `1.0`)."""
    val = float(core_muon_lr_mult)
    if (not math.isfinite(val)) or val < 0.0:
        raise ValueError(f"core_muon_lr_mult must be finite and >= 0.0, got {core_muon_lr_mult!r}")
    if cfg.rec_core_len <= 0 or cfg.rec_loops <= 1:
        return 1.0
    if val > 0.0:
        return val
    return 1.0 / math.sqrt(float(cfg.rec_loops))


def _is_tied_core_layer_key(key: str, cfg: V72ModelConfig) -> bool:
    """Return True iff `key` belongs to a tied-core physical layer `layers.{pl}.*`."""
    if cfg.rec_core_len <= 0 or cfg.rec_loops <= 1 or not key.startswith("layers."):
        return False
    parts = key.split(".", 2)
    if len(parts) < 3 or not parts[1].isdigit():
        return False
    pl = int(parts[1])
    return cfg.rec_core_start <= pl < (cfg.rec_core_start + cfg.rec_core_len)


def init_opt_state(
    params: ParamsDict,
    cfg: V72ModelConfig,
    *,
    use_muon: bool = True,
    enable_hyperball: bool = False,
    opt_mode: str = "muon",
    pion_warmup_adam: bool = False,
    enable_smooth_gpa: bool = False,
    rl_cfg: V72RlConfig | None = None,
    core_muon_lr_mult: float = 0.0,
) -> OptState:
    resolve_core_muon_lr_mult(cfg, core_muon_lr_mult)
    use_gpa = (
        _is_smooth_gpa_active(cfg, rl_cfg)
        if rl_cfg is not None
        else bool(enable_smooth_gpa and (not cfg.is_priv_qcritic))
    )
    if use_gpa and (enable_hyperball or (rl_cfg is not None and bool(rl_cfg.enable_hyperball))):
        raise ValueError("Smooth GPA incompatible with Soft-Hyperball")
    if use_gpa and rl_cfg is not None:
        mu_x = float(getattr(rl_cfg, "actor_gpa_mu_x", 0.0))
        mu_y = float(getattr(rl_cfg, "actor_gpa_mu_y", 0.0))
        if not (0.0 < mu_x < 1.0 and 0.0 < mu_y <= 1.0):
            raise ValueError(
                f"Smooth GPA requires mu_x in (0, 1) and mu_y in (0, 1], got mu_x={mu_x}, mu_y={mu_y}"
            )
    slices = muon_slice_map(cfg) if use_muon else {}
    muon_m = {k: jnp.zeros_like(v, dtype=jnp.float32) for k, v in params.items() if k in slices}
    all_adam = (not use_muon) or bool(pion_warmup_adam)
    adam_m = {
        k: jnp.zeros_like(v, dtype=jnp.float32)
        for k, v in params.items()
        if (all_adam or (k not in slices))
    }
    adam_v = {
        k: jnp.zeros_like(v, dtype=jnp.float32)
        for k, v in params.items()
        if (all_adam or (k not in slices))
    }
    hyperball_r: ParamsDict | None = None
    if use_muon and enable_hyperball:
        sl_counts = region_a_slice_counts(cfg, opt_mode=opt_mode)
        hyperball_r = {
            k: jnp.zeros((n_sl,), dtype=jnp.float32) for k, n_sl in sl_counts.items() if k in params
        }
    gpa_z: ParamsDict | None = (
        {k: jnp.array(v, dtype=jnp.float32, copy=True) for k, v in params.items()}
        if use_gpa
        else None
    )
    return OptState(
        step=jnp.int32(0),
        muon_m=muon_m,
        adam_m=adam_m,
        adam_v=adam_v,
        hyperball_r=hyperball_r,
        gpa_z=gpa_z,
    )


def resolve_opt_mode(rl_cfg: V72RlConfig) -> str:
    """Resolve effective optimizer mode in {'adamw', 'muon', 'pion'} cleanly."""
    mode = str(getattr(rl_cfg, "opt_mode", "auto")).strip().lower()
    if mode == "auto":
        return "muon" if rl_cfg.use_muon else "adamw"
    if mode in ("adamw", "clean_adamw", "cautious_adamw"):
        return "adamw"
    if mode not in ("muon", "pion"):
        raise ValueError(
            f"Unknown opt_mode {mode!r}; expected 'auto', 'pion', 'muon', 'adamw', 'clean_adamw', or 'cautious_adamw'"
        )
    return mode


def _ns_wide(
    X: jax.Array,
    *,
    ns_mode: str = "polar_express",
    ns_iters: int = 5,
    bf16_ns: bool = False,
    pion_kp: int = 2,
    pion_ks: int = 3,
) -> jax.Array:
    """5-step Newton-Schulz orthogonalization / Pion High-Pass NS for wide/square X [m, n], m <= n."""
    if ns_mode == "pion":
        # Strictly Promotion-then-Suppression (P-then-S, arXiv:2605.19282 Eqs. 7-8)
        coeffs: tuple[tuple[float, float, float], ...] = (PION_PROMO,) * int(pion_kp) + (
            PION_SUPP,
        ) * int(pion_ks)
        total_iters = len(coeffs)
    else:
        coeffs = POLAR_EXPRESS_5 if ns_iters >= 5 else ((3.4445, -4.7750, 2.0315),) * ns_iters
        total_iters = int(ns_iters)
    dot_prec = lax.Precision.DEFAULT if bf16_ns else lax.Precision.HIGHEST
    for k in range(total_iters):
        a, b, c = coeffs[min(k, len(coeffs) - 1)]
        X_in = X.astype(jnp.bfloat16) if bf16_ns else X
        A = lax.dot_general(
            X_in,
            X_in,
            (((1,), (1,)), ((), ())),
            precision=dot_prec,
            preferred_element_type=jnp.float32,
        )  # [m, m]
        A_in = A.astype(jnp.bfloat16) if bf16_ns else A
        A2 = lax.dot_general(
            A_in,
            A_in,
            (((1,), (0,)), ((), ())),
            precision=dot_prec,
            preferred_element_type=jnp.float32,
        )
        B = b * A + c * A2
        B_in = B.astype(jnp.bfloat16) if bf16_ns else B
        BX = lax.dot_general(
            B_in,
            X_in,
            (((1,), (0,)), ((), ())),
            precision=dot_prec,
            preferred_element_type=jnp.float32,
        )
        X = BX if a == 0.0 else (a * X_in.astype(jnp.float32) + BX)
        if bf16_ns:
            X = X.astype(jnp.bfloat16)
    return X.astype(jnp.float32)


def _polar_express_5_wide(X: jax.Array, *, ns_iters: int = 5, bf16_ns: bool = False) -> jax.Array:
    """5-step Polar Express orthogonalization for wide/square matrix X of shape [m, n], m <= n."""
    return _ns_wide(X, ns_mode="polar_express", ns_iters=ns_iters, bf16_ns=bf16_ns)


def _muon_step_slices_batch(
    W_batch: jax.Array,  # [S, m, n] f32
    G_batch: jax.Array,  # [S, m, n] f32
    M_batch: jax.Array,  # [S, m, n] f32
    *,
    lr_muon: jax.Array,
    muon_wd: float,
    beta1: float,
    ns_iters: int,
    rms_scale: float,
    bf16_ns: bool,
    cautious_wd: bool,
    skip_nf: jax.Array,
    ns_mode: str = "polar_express",
    pion_kp: int = 2,
    pion_ks: int = 3,
    enable_hyperball: bool = False,
    hyperball_lr_scale: float = 1.0,
    is_simbav2_row_unit: bool = False,
    R_batch: jax.Array
    | None = None,  # [S] f32 snapshotted Soft-Hyperball radii (0 => capture once)
    lr_mult_batch: jax.Array | None = None,  # optional [S] f32 per-slice LR multiplier
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Batched vmapped MuonV72 / Pion High-Pass NS (+ optional Soft-Hyperball) over S slices of shape (m, n)."""
    del (
        hyperball_lr_scale
    )  # P0-04: unified CUDA Soft-Hyperball step scale = 1.0 (no 0.2*sqrt(n) skew)
    S, m, n = W_batch.shape
    tall = m > n
    eff_rms_scale = float(rms_scale) * math.sqrt(float(max(m, n)))
    kappa = 1.01 if (ns_mode == "pion" or ns_iters >= 5) else 1.0
    R_in = (
        R_batch.astype(jnp.float32) if R_batch is not None else jnp.zeros((S,), dtype=jnp.float32)
    )
    lr_m_in = (
        lr_mult_batch.astype(jnp.float32)
        if lr_mult_batch is not None
        else jnp.ones((S,), dtype=jnp.float32)
    )

    def _one_slice(
        W: jax.Array,
        G: jax.Array,
        M: jax.Array,
        R_stored: jax.Array,
        lr_mult_s: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        lr_s = lr_muon * lr_mult_s
        # EMA-weighted Nesterov momentum (opt_muon_v72.cu:144-146)
        M_new = beta1 * M + (1.0 - beta1) * G
        x0_raw = beta1 * M_new + (1.0 - beta1) * G
        s_g = jnp.sum(G * G)
        s_x = jnp.sum(x0_raw * x0_raw)
        has_grad = s_g > 0.0
        frob = jnp.where(has_grad, jnp.sqrt(jnp.maximum(s_x, 0.0)), 0.0)
        inv_frob = jnp.where(has_grad & (frob > 1.0e-12), 1.0 / (kappa * frob + 1.0e-7), 0.0)
        X0 = x0_raw * inv_frob
        if bf16_ns:
            X0 = X0.astype(jnp.bfloat16)
        if tall:
            X5 = _ns_wide(
                jnp.swapaxes(X0, 0, 1),
                ns_mode=ns_mode,
                ns_iters=ns_iters,
                bf16_ns=bf16_ns,
                pion_kp=pion_kp,
                pion_ks=pion_ks,
            )
            X5 = jnp.swapaxes(X5, 0, 1)
        else:
            X5 = _ns_wide(
                X0,
                ns_mode=ns_mode,
                ns_iters=ns_iters,
                bf16_ns=bf16_ns,
                pion_kp=pion_kp,
                pion_ks=pion_ks,
            )
        if enable_hyperball and (not is_simbav2_row_unit):
            # v7.2.1 Soft-Hyperball (floor = 1.0, wd = 0.0, snapshotted non-drifting R_l):
            # Capture R_l ONCE on the first active Hyperball step (never Gen 0 when delayed)
            # and reuse R_stored verbatim on every subsequent step so FP32 rounding never drifts.
            cur_r = jnp.sqrt(jnp.maximum(jnp.sum(W * W), 1.0e-12))
            R = jnp.where(R_stored > 0.0, R_stored, cur_r)
            u_frob = jnp.sqrt(jnp.maximum(jnp.sum(X5 * X5), 0.0))
            u_hat = jnp.where(has_grad & (u_frob > 1.0e-12), X5 / jnp.maximum(u_frob, 1.0), 0.0)
            W_tilde = W - (lr_s * R) * u_hat
            wt_norm = jnp.sqrt(jnp.maximum(jnp.sum(W_tilde * W_tilde), 1.0e-12))
            W_upd = jnp.where(has_grad, W_tilde * (R / wt_norm), W)
            R_new = jnp.where(skip_nf, R_stored, R)
        elif enable_hyperball and is_simbav2_row_unit:
            # Row-wise tangent projection on SimBaV2 unit-sphere rows (Muown, exact / ||W[r]||^2)
            # unified with Soft-Hyperball floor = 1.0, snapshotted R_l, and zero WD.
            w_row_sq = jnp.maximum(jnp.sum(W * W, axis=-1, keepdims=True), 1.0e-12)
            x_tan = X5 - (jnp.sum(X5 * W, axis=-1, keepdims=True) / w_row_sq) * W
            cur_r = jnp.sqrt(jnp.maximum(jnp.sum(W * W), 1.0e-12))
            R = jnp.where(R_stored > 0.0, R_stored, cur_r)
            u_frob = jnp.sqrt(jnp.maximum(jnp.sum(x_tan * x_tan), 0.0))
            u_hat = jnp.where(has_grad & (u_frob > 1.0e-12), x_tan / jnp.maximum(u_frob, 1.0), 0.0)
            W_upd = jnp.where(has_grad, W - (lr_s * R) * u_hat, W)
            R_new = jnp.where(skip_nf, R_stored, R)
        else:
            u = jnp.where(has_grad, X5 * eff_rms_scale, 0.0)
            if (not is_simbav2_row_unit) and (muon_wd > 0.0):
                wd_cond = (u * W > 0.0) if cautious_wd else has_grad
                wd_term = jnp.where(wd_cond, lr_s * muon_wd * W, 0.0)
            else:
                wd_term = 0.0
            W_upd = W - lr_s * u - wd_term
            R_new = R_stored
        return (
            jnp.where(skip_nf, W, W_upd),
            jnp.where(skip_nf, M, M_new),
            R_new,
        )

    return jax.vmap(_one_slice)(W_batch, G_batch, M_batch, R_in, lr_m_in)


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
        if gate_wd_on_nonzero_grad:
            has_grad = jnp.any(gf != 0.0)
            wd_cond = (has_grad & ((u * wf) > 0.0)) if cautious_wd else has_grad
            wd_term = jnp.where(wd_cond, lr * wd * wf, 0.0)
        else:
            wd_term = (
                jnp.where((u * wf) > 0.0, lr * wd * wf, 0.0) if cautious_wd else (lr * wd * wf)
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
        wd_term = jnp.where(wd_active, lr_eff * wd * W, 0.0)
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


def _simbav2_row_l2_proj(w: jax.Array, eps: float = 1.0e-6) -> jax.Array:
    """Exact per-row unit-sphere L2 projection on critic.w_sb1/2 (v8_simbav2_hlgauss.cu:197-243)."""
    return w * lax.rsqrt(jnp.sum(w * w, axis=-1, keepdims=True) + eps)


def _pion_s1_spectral_guard_batch(
    W_batch: jax.Array,  # [K, m, n] f32
    *,
    lr_eff: jax.Array,
    beta: float,
) -> jax.Array:
    """Stateless 2-step power-iteration leading-singular-value shrinkage toward isotropic spectrum.

    Contracts only the excess leading singular value `max(sigma_1 - sigma_rms, 0)` along the rank-1
    top singular subspace `u @ v^T`, strictly shrinking `s_1` on spiky matrices while leaving all
    bulk singular values (`sigma_2..sigma_r`) and `eRank` intact, with zero extra optimizer state.
    """
    _, m, n = W_batch.shape
    inv_sqrt_r = jnp.float32(1.0 / math.sqrt(float(min(m, n))))
    step_scale = jnp.minimum(lr_eff.astype(jnp.float32) * jnp.float32(beta), jnp.float32(0.5))

    def _norm_vec(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        nrm = jnp.sqrt(jnp.maximum(jnp.sum(x * x), 0.0))
        safe = jnp.maximum(nrm, jnp.float32(1.0e-12))
        return jnp.where(nrm > 1.0e-12, x / safe, jnp.float32(0.0)), nrm

    def _one_mat(W: jax.Array) -> jax.Array:
        wf = W.astype(jnp.float32)
        # Initialize deterministically from the maximum-L2-norm column so symmetric/zero-sum
        # leading singular vectors never cancel out on step 0.
        col_sq = jnp.sum(wf * wf, axis=0)
        j_max = jnp.argmax(col_sq)
        u, _ = _norm_vec(wf[:, j_max])

        v, _ = _norm_vec(
            lax.dot_general(wf, u, (((0,), (0,)), ((), ())), precision=lax.Precision.HIGHEST)
        )
        u, _ = _norm_vec(
            lax.dot_general(wf, v, (((1,), (0,)), ((), ())), precision=lax.Precision.HIGHEST)
        )
        v, _ = _norm_vec(
            lax.dot_general(wf, u, (((0,), (0,)), ((), ())), precision=lax.Precision.HIGHEST)
        )
        u, sigma_1 = _norm_vec(
            lax.dot_general(wf, v, (((1,), (0,)), ((), ())), precision=lax.Precision.HIGHEST)
        )

        frob = jnp.sqrt(jnp.maximum(jnp.sum(wf * wf), 0.0))
        sigma_rms = frob * inv_sqrt_r
        excess = jnp.maximum(sigma_1 - sigma_rms, jnp.float32(0.0))
        return wf - (step_scale * excess) * jnp.outer(u, v)

    return jax.vmap(_one_mat)(W_batch)


_NAP_W_OUT_CAP_KEYS: tuple[str, ...] = ("scorer.w_out", "readout.w_tile", "readout.w_glob")


def _apply_nap_w_out_cap(
    w: jax.Array,
    cap: float,
) -> jax.Array:
    """Apply 1-sided per-output-vector L2 ball cap to actor output readout weights.

    Caps `||w||_2 <= cap` for 1D `scorer.w_out` `[W]`, and caps each action-slot row
    `||w[s]||_2 <= cap` independently for 2D `readout.w_tile` `[K_tile, W]` and
    `readout.w_glob` `[4, W]` so per-tile slots share the same logit-norm bound.
    """
    r_cap = jnp.float32(cap)
    wf = w.astype(jnp.float32)
    w_norm = jnp.sqrt(jnp.sum(wf * wf, axis=-1, keepdims=True) + jnp.float32(1.0e-12))
    return jnp.where(w_norm > r_cap, wf * (r_cap / w_norm), wf).astype(w.dtype)


def _apply_nap_gamma_decay(
    g_cur: jax.Array,
    g_dec: float,
    g_thr: float,
) -> jax.Array:
    """Apply soft RMSNorm gamma decay toward 1.0 past RMS drift threshold."""
    a_f = jnp.float32(g_dec)
    one_m_a = jnp.float32(1.0 - g_dec)
    thr_f = jnp.float32(g_thr)
    gf = g_cur.astype(jnp.float32)
    drift = jnp.sqrt(jnp.mean((gf - jnp.float32(1.0)) ** 2))
    return jnp.where(drift > thr_f, one_m_a * gf + a_f, gf).astype(g_cur.dtype)


def recover_gpa_primal_x(
    params_y: ParamsDict,
    gpa_z: ParamsDict | None,
    mu_y: float,
    cfg: V72ModelConfig,
    rl_cfg: V72RlConfig,
) -> ParamsDict:
    """Recover Smooth GPA primal iterate `x = (y - (1 - mu_y) * z) / mu_y` with manifold re-projection.

    Because `(1 - 1 / mu_y) < 0` extrapolates outside the convex hull of `(y, z)`, re-applies
    SimBaV2 unit-sphere row projection, `nap_w_out_cap`, and `project_s3_equiv_params` for safe
    checkpoint persistence and evaluation.
    """
    if gpa_z is None:
        return {k: jnp.array(v, copy=True) for k, v in params_y.items()}
    my = float(mu_y)
    if not (0.0 < my <= 1.0):
        raise ValueError(f"recover_gpa_primal_x requires mu_y in (0, 1], got {mu_y!r}")
    inv_my = jnp.float32(1.0 / my)
    z_coeff = jnp.float32(1.0 - 1.0 / my)
    x_out: ParamsDict = {}
    for k, y_v in params_y.items():
        if k.startswith("_") or (k not in gpa_z):
            x_out[k] = y_v
            continue
        yf = y_v.astype(jnp.float32)
        zf = gpa_z[k].astype(jnp.float32)
        x_out[k] = (inv_my * yf + z_coeff * zf).astype(y_v.dtype)

    for sb_key in ("critic.w_sb1", "critic.w_sb2"):
        if sb_key in x_out:
            x_out[sb_key] = _simbav2_row_l2_proj(
                x_out[sb_key].astype(jnp.float32), eps=cfg.rms_eps
            ).astype(x_out[sb_key].dtype)

    w_cap_base = float(getattr(rl_cfg, "nap_w_out_cap", 0.0))
    if (w_cap_base > 0.0) and (not cfg.is_priv_qcritic):
        for cap_key in _NAP_W_OUT_CAP_KEYS:
            if cap_key in x_out:
                x_out[cap_key] = _apply_nap_w_out_cap(x_out[cap_key], w_cap_base)

    if cfg.enable_s3_equiv:
        x_out = project_s3_equiv_params(x_out)
    return x_out


def optimizer_step(
    params: ParamsDict,
    grads: ParamsDict,
    opt_state: OptState,
    cfg: V72ModelConfig,
    *,
    lr: jax.Array,
    region_b_wd: float,
    rl_cfg: V72RlConfig,
    muon_wd: float | None = None,
    gen: int | None = None,
    pion_active_override: bool | None = None,
    hb_active_override: bool | None = None,
    region_a_lr_mult: jax.Array | float | None = None,
    reset_muon_m: jax.Array | bool | None = None,
    v73_new_layer_lr_mult: jax.Array | float | None = None,
    l2_init_params: ParamsDict | None = None,
    l2_init_wd: float = 0.0,
    core_muon_lr_mult: float | None = None,
) -> tuple[ParamsDict, OptState, OptMetrics]:
    """Execute one complete Hydra3 v7.2.1/v7.3 optimizer step (Global Clip -> Pion/MuonV72/AdamW -> GPA -> SimBaV2 L2)."""
    use_gpa = _is_smooth_gpa_active(cfg, rl_cfg)
    if use_gpa and (rl_cfg.enable_hyperball or bool(hb_active_override)):
        raise ValueError("Smooth GPA incompatible with Soft-Hyperball")
    gpa_mu_x = float(getattr(rl_cfg, "actor_gpa_mu_x", 0.0))
    gpa_mu_y = float(getattr(rl_cfg, "actor_gpa_mu_y", 0.0))
    if use_gpa and not (0.0 < gpa_mu_x < 1.0 and 0.0 < gpa_mu_y <= 1.0):
        raise ValueError(
            f"Smooth GPA requires mu_x in (0, 1) and mu_y in (0, 1], got mu_x={gpa_mu_x}, mu_y={gpa_mu_y}"
        )
    if (
        rl_cfg.enable_hyperball or bool(hb_active_override)
    ) and cfg.wire_version >= WIRE_VERSION_V73:
        raise ValueError(
            "enable_hyperball=True is incompatible with wire_version >= 7: Soft-Hyperball "
            "snapshots R = 1e-6 on zero-init scorer.w_hero_seat and freezes it permanently."
        )
    slices_map = muon_slice_map(cfg)

    # 1. Exact global L2 norm + nonfinite scan across Region A + B
    sum_sq_a = jnp.float32(0.0)
    sum_sq_b = jnp.float32(0.0)
    has_nf = jnp.bool_(False)
    for k, g in grads.items():
        gf = g.astype(jnp.float32)
        has_nf = has_nf | (~jnp.all(jnp.isfinite(gf)))
        sq = jnp.sum(gf * gf)
        if k in slices_map:
            sum_sq_a = sum_sq_a + sq
        else:
            sum_sq_b = sum_sq_b + sq
    sum_sq_total = sum_sq_a + sum_sq_b
    has_nf = has_nf | (~jnp.isfinite(sum_sq_total))
    gn_total = jnp.sqrt(jnp.maximum(sum_sq_total, 0.0))

    max_gn = float(rl_cfg.max_grad_norm)
    clip_scale = jnp.where(
        has_nf,
        jnp.float32(0.0),
        jnp.where(
            (max_gn > 0.0) & (gn_total > max_gn) & (gn_total > 1.0e-12),
            max_gn / jnp.maximum(gn_total, 1.0e-12),
            jnp.float32(1.0),
        ),
    )
    # CRITICAL P0 FIX: never form NaN * 0.0 = NaN! Gate nonfinite grads to exact 0.0 before scaling.
    clipped_grads = {
        k: jnp.where(has_nf, jnp.float32(0.0), g.astype(jnp.float32)) * clip_scale
        for k, g in grads.items()
    }
    if cfg.enable_s3_equiv:
        clipped_grads = project_s3_equiv_grads(clipped_grads)

    new_params: ParamsDict = {}
    new_muon_m: ParamsDict = {}
    new_adam_m: ParamsDict = {}
    new_adam_v: ParamsDict = {}
    new_hyperball_r: ParamsDict | None = opt_state.hyperball_r

    step_cand = opt_state.step + jnp.int32(1)
    step_new = jnp.where(has_nf, opt_state.step, step_cand)
    t_f = jnp.maximum(step_cand, jnp.int32(1)).astype(jnp.float32)
    bc1_inv = 1.0 / (1.0 - (rl_cfg.adam_beta1**t_f))
    bc2_inv = 1.0 / (1.0 - (rl_cfg.adam_beta2**t_f))

    eff_mode = resolve_opt_mode(rl_cfg)
    stage_start = int(getattr(rl_cfg, "stage_start_gen", 0))
    eff_gen = (
        (max(1, int(gen) - stage_start) if stage_start > 0 else int(gen))
        if gen is not None
        else None
    )
    pion_start = int(getattr(rl_cfg, "pion_start_gen", 0))
    hb_start = int(getattr(rl_cfg, "hyperball_start_gen", 0))

    if eff_mode == "adamw":
        use_adamw_phase = True
        in_pion_warmup = False
    elif pion_active_override is not None:
        use_adamw_phase = not bool(pion_active_override)
        in_pion_warmup = use_adamw_phase and (eff_mode == "pion")
    elif eff_mode == "pion" and pion_start > 0 and eff_gen is not None:
        use_adamw_phase = eff_gen <= pion_start
        in_pion_warmup = use_adamw_phase
    else:
        use_adamw_phase = False
        in_pion_warmup = False

    if use_adamw_phase:
        hb_active = False
    elif hb_active_override is not None:
        hb_active = bool(hb_active_override)
    elif bool(rl_cfg.enable_hyperball):
        hb_active = True if (hb_start <= 0 or eff_gen is None) else (eff_gen > hb_start)
    else:
        hb_active = False

    if reset_muon_m is not None:
        eff_reset_muon_m: jax.Array | None = jnp.asarray(reset_muon_m, dtype=jnp.bool_)
    elif (
        (not use_adamw_phase)
        and eff_mode == "pion"
        and pion_start > 0
        and eff_gen is not None
        and eff_gen == (pion_start + 1)
    ):
        eff_reset_muon_m = jnp.bool_(True)
    else:
        eff_reset_muon_m = None

    if region_a_lr_mult is not None:
        eff_ra_ramp: jax.Array = jnp.asarray(region_a_lr_mult, dtype=jnp.float32)
    elif (not use_adamw_phase) and eff_mode == "pion" and pion_start > 0 and eff_gen is not None:
        eff_ra_ramp = jnp.float32(min(1.0, float(eff_gen - pion_start) / 20.0))
    else:
        eff_ra_ramp = jnp.float32(1.0)

    dw_lr_mult = float(getattr(rl_cfg, "event_gru_dw_lr_mult", 1.0))
    eff_v73_mult: float | jax.Array
    if v73_new_layer_lr_mult is not None:
        eff_v73_mult = v73_new_layer_lr_mult
    elif (
        cfg.wire_version >= WIRE_VERSION_V73
        or bool(getattr(cfg, "retro_event_residual", False))
        or any(k in params for k in V73_WIRE_KEYS)
        or any(k in params for k in RETRO_RESIDUAL_KEYS)
    ):
        eff_v73_mult = v73_new_layer_lr_mult_for_gen(eff_gen, rl_cfg)
    else:
        eff_v73_mult = 1.0
    v73_mult_active = isinstance(eff_v73_mult, jax.Array) or (
        abs(float(eff_v73_mult) - 1.0) > 1.0e-7
    )

    raw_core_mult = (
        float(core_muon_lr_mult)
        if core_muon_lr_mult is not None
        else float(getattr(rl_cfg, "core_muon_lr_mult", 0.0))
    )
    eff_core_mult = resolve_core_muon_lr_mult(cfg, raw_core_mult)
    core_mult_active = abs(eff_core_mult - 1.0) > 1.0e-7

    rb_lr_mults: dict[str, float | jax.Array] = {}
    if abs(dw_lr_mult - 1.0) > 1.0e-7:
        rb_lr_mults["event_gru.dw1_w"] = dw_lr_mult
        rb_lr_mults["event_gru.dw2_w"] = dw_lr_mult
    draw_cv37_lr_mult = float(getattr(rl_cfg, "draw_cv37_lr_mult", 1.0))
    if abs(draw_cv37_lr_mult - 1.0) > 1.0e-7:
        for k_dcv in params:
            if k_dcv.startswith("draw_cv37."):
                rb_lr_mults[k_dcv] = draw_cv37_lr_mult
    if core_mult_active:
        for pl in range(cfg.rec_core_start, cfg.rec_core_start + cfg.rec_core_len):
            k_bg = f"layers.{pl}.b_graph"
            if k_bg in params:
                rb_lr_mults[k_bg] = eff_core_mult
    if v73_mult_active:
        for k_v73 in _V73_REGION_B_KEYS:
            if k_v73 in params:
                rb_lr_mults[k_v73] = eff_v73_mult
    all_adam_lr_mults: dict[str, float | jax.Array] | None = dict(rb_lr_mults)
    if core_mult_active:
        for k_ra in slices_map:
            if _is_tied_core_layer_key(k_ra, cfg) and (k_ra in params):
                all_adam_lr_mults[k_ra] = eff_core_mult
    if v73_mult_active and ("scorer.w_hero_seat" in params):
        all_adam_lr_mults["scorer.w_hero_seat"] = eff_v73_mult
    if not all_adam_lr_mults:
        all_adam_lr_mults = None
    dw_lr_mults: dict[str, float | jax.Array] | None = rb_lr_mults if rb_lr_mults else None

    # During pion_start_gen AdamW warmup, enforce Clean decoupled AdamW (cautious=False).
    use_cautious_mask = (
        False if in_pion_warmup else bool(getattr(rl_cfg, "cautious_adam_mask", False))
    )
    use_cautious_wd = False if in_pion_warmup else bool(getattr(rl_cfg, "cautious_wd", False))
    l2_wd_f = float(l2_init_wd)
    use_l2_init = (l2_init_params is not None) and (l2_wd_f > 0.0)
    l2_wd_j = jnp.float32(l2_wd_f) if use_l2_init else None

    # Smooth GPA (arXiv:2512.17131 Eq. 12): inner step + WD + L2-Init + s1_guard act strictly on z.
    gpa_z_in: ParamsDict | None = None
    if use_gpa:
        if opt_state.gpa_z is not None:
            gpa_z_in = {
                k: (
                    opt_state.gpa_z[k].astype(jnp.float32)
                    if k in opt_state.gpa_z
                    else params[k].astype(jnp.float32)
                )
                for k in params
            }
        else:
            gpa_z_in = {k: params[k].astype(jnp.float32) for k in params}
    base_params: ParamsDict = gpa_z_in if (use_gpa and gpa_z_in is not None) else params

    if use_adamw_phase:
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
            for k in all_keys:
                if (
                    param_allows_wd(k)
                    and (not is_simbav2_row_unit(k))
                    and (not k.startswith("draw_cv37."))
                    and (k in l2_init_params)
                ):
                    m_k_aw: float | jax.Array = (
                        all_adam_lr_mults.get(k, 1.0) if all_adam_lr_mults is not None else 1.0
                    )
                    if isinstance(m_k_aw, jax.Array):
                        lr_k_aw = lr * m_k_aw.astype(jnp.float32)
                    elif abs(float(m_k_aw) - 1.0) > 1.0e-7:
                        lr_k_aw = lr * jnp.float32(m_k_aw)
                    else:
                        lr_k_aw = lr
                    w_old_f = base_params[k].astype(jnp.float32)
                    w_init_f = l2_init_params[k].astype(jnp.float32)
                    l2_step_aw = (lr_k_aw * l2_wd_j) * (w_old_f - w_init_f)
                    if _is_zero_grad_wd_gated_key(k):
                        l2_step_aw = jnp.where(
                            jnp.any(clipped_grads[k] != 0.0), l2_step_aw, jnp.float32(0.0)
                        )
                    w_dec = new_params[k].astype(jnp.float32) - l2_step_aw
                    new_params[k] = jnp.where(
                        has_nf, base_params[k], w_dec.astype(base_params[k].dtype)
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
    else:
        # 2. Region A — Stacked vmapped Pion High-Pass NS (Per-Head Pion(2,3) + Whole-Matrix Pion(3,2))
        #    or Polar Express-5 MuonV72 (+ optional Soft-Hyperball with snapshotted R_l).
        is_pion = eff_mode == "pion"
        H = cfg.heads
        d_head = cfg.head_dim
        eff_ra_ratio = (
            float(getattr(rl_cfg, "hyperball_muon_lr_ratio", rl_cfg.muon_lr_ratio))
            if hb_active
            else float(rl_cfg.muon_lr_ratio)
        )
        lr_muon = lr * jnp.float32(eff_ra_ratio) * eff_ra_ramp
        eff_muon_wd = (
            0.0 if hb_active else (float(rl_cfg.muon_wd) if muon_wd is None else float(muon_wd))
        )
        # Group key: (m, n, ns_mode, kp, ks, col_sliced, is_simbav2)
        groups: dict[tuple[int, int, str, int, int, bool, bool], list[tuple[str, int]]] = {}
        for k, n_sl in slices_map.items():
            rows, cols = base_params[k].shape
            is_sb = is_simbav2_row_unit(k)
            if is_pion and k.endswith(".w_qgkv"):
                # Per-head row-sliced [4*H, 64, W] -> Pion(2, 3) (arXiv:2605.19282)
                g_key = (d_head, cols, "pion", 2, 3, False, False)
                groups.setdefault(g_key, []).append((k, 4 * H))
            elif is_pion and k.endswith(".w_o"):
                # CRITICAL LAYOUT: w_o is [out=W, in=H*64], so head h occupies COLUMNS h*64..(h+1)*64!
                # Column-slice via (W, H, 64) -> transpose(1,0,2) = (H, W, 64) -> Pion(2, 3) -> transpose back!
                g_key = (rows, d_head, "pion", 2, 3, True, False)
                groups.setdefault(g_key, []).append((k, H))
            elif is_pion:
                # Whole-matrix FFN / EditScorer / Critic -> Pion(3, 2) (zero vanishing-cliff risk!)
                g_key = (rows // n_sl, cols, "pion", 3, 2, False, is_sb)
                groups.setdefault(g_key, []).append((k, n_sl))
            else:
                g_key = (rows // n_sl, cols, "polar_express", 0, 0, False, is_sb)
                groups.setdefault(g_key, []).append((k, n_sl))

        hb_r_out: ParamsDict | None = {} if hb_active else None
        for (m, n, ns_m, kp, ks, col_sl, is_sb), entries in groups.items():
            w_list, g_list, m_list, r_list, lm_list = [], [], [], [], []
            counts: list[tuple[str, int, tuple[int, int]]] = []
            has_lr_mult_in_group = (
                v73_mult_active and any(k == "scorer.w_hero_seat" for k, _ in entries)
            ) or (core_mult_active and any(_is_tied_core_layer_key(k, cfg) for k, _ in entries))
            for k, n_sl in entries:
                orig_shape = base_params[k].shape
                if col_sl:
                    w_list.append(jnp.transpose(base_params[k].reshape(m, n_sl, n), (1, 0, 2)))
                    g_list.append(jnp.transpose(clipped_grads[k].reshape(m, n_sl, n), (1, 0, 2)))
                    m_list.append(jnp.transpose(opt_state.muon_m[k].reshape(m, n_sl, n), (1, 0, 2)))
                else:
                    w_list.append(base_params[k].reshape(n_sl, m, n))
                    g_list.append(clipped_grads[k].reshape(n_sl, m, n))
                    m_list.append(opt_state.muon_m[k].reshape(n_sl, m, n))
                if hb_active:
                    if (
                        opt_state.hyperball_r is not None
                        and k in opt_state.hyperball_r
                        and opt_state.hyperball_r[k].shape == (n_sl,)
                    ):
                        r_list.append(opt_state.hyperball_r[k].astype(jnp.float32))
                    else:
                        r_list.append(jnp.zeros((n_sl,), dtype=jnp.float32))
                if has_lr_mult_in_group:
                    if v73_mult_active and k == "scorer.w_hero_seat":
                        lm_list.append(
                            jnp.full((n_sl,), jnp.asarray(eff_v73_mult, dtype=jnp.float32))
                        )
                    elif core_mult_active and _is_tied_core_layer_key(k, cfg):
                        lm_list.append(jnp.full((n_sl,), jnp.float32(eff_core_mult)))
                    else:
                        lm_list.append(jnp.ones((n_sl,), dtype=jnp.float32))
                counts.append((k, n_sl, orig_shape))
            W_b = jnp.concatenate(w_list, axis=0)
            G_b = jnp.concatenate(g_list, axis=0)
            M_b = jnp.concatenate(m_list, axis=0)
            if eff_reset_muon_m is not None:
                M_b = jnp.where(eff_reset_muon_m, jnp.float32(0.0), M_b)
            R_b = jnp.concatenate(r_list, axis=0) if hb_active else None
            LM_b = jnp.concatenate(lm_list, axis=0) if has_lr_mult_in_group else None
            W_out, M_out, R_out = _muon_step_slices_batch(
                W_b,
                G_b,
                M_b,
                lr_muon=lr_muon,
                muon_wd=eff_muon_wd,
                beta1=rl_cfg.muon_beta1,
                ns_iters=rl_cfg.muon_ns_iters,
                rms_scale=rl_cfg.muon_rms_scale,
                bf16_ns=rl_cfg.muon_bf16_ns,
                cautious_wd=use_cautious_wd,
                skip_nf=has_nf,
                ns_mode=ns_m,
                pion_kp=kp,
                pion_ks=ks,
                enable_hyperball=hb_active,
                is_simbav2_row_unit=is_sb,
                R_batch=R_b,
                lr_mult_batch=LM_b,
            )
            offset = 0
            for k, n_sl, orig_shape in counts:
                w_sl = W_out[offset : offset + n_sl]
                m_sl = M_out[offset : offset + n_sl]
                if col_sl:
                    new_params[k] = jnp.transpose(w_sl, (1, 0, 2)).reshape(orig_shape)
                    new_muon_m[k] = jnp.transpose(m_sl, (1, 0, 2)).reshape(orig_shape)
                else:
                    new_params[k] = w_sl.reshape(orig_shape)
                    new_muon_m[k] = m_sl.reshape(orig_shape)
                if hb_r_out is not None:
                    hb_r_out[k] = R_out[offset : offset + n_sl]
                offset += n_sl
        if hb_r_out is not None:
            new_hyperball_r = hb_r_out

        # 2a. Decoupled L2-Init regularization on Region A (exempts SimBaV2 w_sb1/2 & non-WD keys)
        if use_l2_init and (l2_init_params is not None) and (l2_wd_j is not None):
            for k in slices_map:
                if param_allows_wd(k) and (not is_simbav2_row_unit(k)) and (k in l2_init_params):
                    if v73_mult_active and k == "scorer.w_hero_seat":
                        lr_k_ra = lr_muon * jnp.asarray(eff_v73_mult, dtype=jnp.float32)
                    elif core_mult_active and _is_tied_core_layer_key(k, cfg):
                        lr_k_ra = lr_muon * jnp.float32(eff_core_mult)
                    else:
                        lr_k_ra = lr_muon
                    w_old_f = base_params[k].astype(jnp.float32)
                    w_init_f = l2_init_params[k].astype(jnp.float32)
                    l2_step_ra = (lr_k_ra * l2_wd_j) * (w_old_f - w_init_f)
                    if _is_zero_grad_wd_gated_key(k):
                        l2_step_ra = jnp.where(
                            jnp.any(clipped_grads[k] != 0.0), l2_step_ra, jnp.float32(0.0)
                        )
                    w_dec = new_params[k].astype(jnp.float32) - l2_step_ra
                    new_params[k] = jnp.where(
                        has_nf, base_params[k], w_dec.astype(base_params[k].dtype)
                    )

        # 2b. Mild stateless s_1 spectral guard on Region-A w_o and w_down matrices (0.0 => exact no-op)
        s1_beta = float(getattr(rl_cfg, "pion_s1_guard_beta", 0.0))
        if (s1_beta > 0.0) and (not hb_active):
            s1_groups: dict[tuple[int, int], list[str]] = {}
            for k in slices_map:
                if k.endswith((".w_o", ".w_down")) and (k in new_params):
                    s1_groups.setdefault(tuple(int(d) for d in new_params[k].shape), []).append(k)
            for s1_keys in s1_groups.values():
                w_stack = jnp.stack([new_params[k] for k in s1_keys], axis=0)
                w_guarded = _pion_s1_spectral_guard_batch(w_stack, lr_eff=lr_muon, beta=s1_beta)
                for idx_k, k in enumerate(s1_keys):
                    new_params[k] = jnp.where(has_nf, base_params[k], w_guarded[idx_k])

        # 3. SimBaV2 per-row unit-sphere L2 projection on critic.w_sb1 and critic.w_sb2
        if not use_gpa:
            for sb_key in ("critic.w_sb1", "critic.w_sb2"):
                if sb_key in new_params:
                    new_params[sb_key] = jnp.where(
                        has_nf,
                        base_params[sb_key],
                        _simbav2_row_l2_proj(new_params[sb_key], eps=cfg.rms_eps),
                    )

        # 4. Region B — Hybrid native (>=4096) + 2D-packed (<4096) Clean AdamW (NaN-safe, zero norm/bias WD)
        region_b_keys = [k for k in base_params if k not in slices_map]
        rb_p, rb_m, rb_v = _cautious_adamw_update(
            base_params,
            clipped_grads,
            opt_state.adam_m,
            opt_state.adam_v,
            region_b_keys,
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
            key_lr_mults=dw_lr_mults,
        )
        new_params.update(rb_p)
        if use_l2_init and (l2_init_params is not None) and (l2_wd_j is not None):
            for k in region_b_keys:
                if (
                    param_allows_wd(k)
                    and (not is_simbav2_row_unit(k))
                    and (not k.startswith("draw_cv37."))
                    and (k in l2_init_params)
                ):
                    m_k_rb: float | jax.Array = (
                        dw_lr_mults.get(k, 1.0) if dw_lr_mults is not None else 1.0
                    )
                    if isinstance(m_k_rb, jax.Array):
                        lr_k_rb = lr * m_k_rb.astype(jnp.float32)
                    elif abs(float(m_k_rb) - 1.0) > 1.0e-7:
                        lr_k_rb = lr * jnp.float32(m_k_rb)
                    else:
                        lr_k_rb = lr
                    w_old_f = base_params[k].astype(jnp.float32)
                    w_init_f = l2_init_params[k].astype(jnp.float32)
                    l2_step_rb = (lr_k_rb * l2_wd_j) * (w_old_f - w_init_f)
                    if _is_zero_grad_wd_gated_key(k):
                        l2_step_rb = jnp.where(
                            jnp.any(clipped_grads[k] != 0.0), l2_step_rb, jnp.float32(0.0)
                        )
                    w_dec = new_params[k].astype(jnp.float32) - l2_step_rb
                    new_params[k] = jnp.where(
                        has_nf, base_params[k], w_dec.astype(base_params[k].dtype)
                    )
        new_adam_m.update(rb_m)
        new_adam_v.update(rb_v)
        # Preserve any Region-A adam_m/adam_v buffers (from pion_start_gen warmup) for PyTree invariance.
        for k in opt_state.adam_m:
            if k not in new_adam_m:
                new_adam_m[k] = opt_state.adam_m[k]
                new_adam_v[k] = opt_state.adam_v[k]

    # 4b. Smooth GPA Eq. 12 1-extra-buffer displacement update (strictly freezes both y, z on has_nf)
    new_gpa_z: ParamsDict | None = None
    if use_gpa and gpa_z_in is not None:
        mu_x_f = jnp.float32(gpa_mu_x)
        one_m_mux = jnp.float32(1.0 - gpa_mu_x)
        step_coeff = jnp.float32(1.0 - gpa_mu_x * gpa_mu_y)
        new_gpa_z = {}
        new_y: ParamsDict = {}
        for k in params:
            z_old_f = gpa_z_in[k].astype(jnp.float32)
            y_old_f = params[k].astype(jnp.float32)
            z_cand_f = new_params[k].astype(jnp.float32)
            delta_z = jnp.where(has_nf, jnp.float32(0.0), z_cand_f - z_old_f)
            z_next_f = jnp.where(has_nf, z_old_f, z_old_f + delta_z)
            y_next_f = jnp.where(
                has_nf,
                y_old_f,
                mu_x_f * y_old_f + one_m_mux * z_old_f + step_coeff * delta_z,
            )
            new_gpa_z[k] = z_next_f
            new_y[k] = y_next_f.astype(params[k].dtype)
        new_params = new_y
        # Re-project SimBaV2 unit-sphere rows on BOTH z_new and y_new after linear blending
        for sb_key in ("critic.w_sb1", "critic.w_sb2"):
            if sb_key in new_params:
                new_gpa_z[sb_key] = jnp.where(
                    has_nf,
                    gpa_z_in[sb_key],
                    _simbav2_row_l2_proj(new_gpa_z[sb_key], eps=cfg.rms_eps),
                )
                new_params[sb_key] = jnp.where(
                    has_nf,
                    params[sb_key],
                    _simbav2_row_l2_proj(
                        new_params[sb_key].astype(jnp.float32), eps=cfg.rms_eps
                    ).astype(params[sb_key].dtype),
                )

    # 5. SwiGLU-safe NaP (Normalize-and-Project): actor output-head L2 cap + soft RMSNorm gamma decay
    w_cap_base = float(getattr(rl_cfg, "nap_w_out_cap", 0.0))
    if (w_cap_base > 0.0) and (not cfg.is_priv_qcritic):
        for cap_key in _NAP_W_OUT_CAP_KEYS:
            if cap_key in new_params:
                new_params[cap_key] = jnp.where(
                    has_nf,
                    params[cap_key],
                    _apply_nap_w_out_cap(new_params[cap_key], w_cap_base),
                )
                if new_gpa_z is not None and gpa_z_in is not None and (cap_key in new_gpa_z):
                    new_gpa_z[cap_key] = jnp.where(
                        has_nf,
                        gpa_z_in[cap_key],
                        _apply_nap_w_out_cap(new_gpa_z[cap_key], w_cap_base),
                    )

    g_dec = float(getattr(rl_cfg, "nap_gamma_decay", 0.0))
    g_thr = float(getattr(rl_cfg, "nap_gamma_drift_thr", 0.03))
    if g_dec > 0.0:
        for k in list(new_params.keys()):
            leaf = k.rsplit(".", 1)[-1]
            if leaf == "gamma" or leaf.startswith("gamma_"):
                new_params[k] = jnp.where(
                    has_nf,
                    params[k],
                    _apply_nap_gamma_decay(new_params[k], g_dec, g_thr),
                )
                if new_gpa_z is not None and gpa_z_in is not None and (k in new_gpa_z):
                    new_gpa_z[k] = jnp.where(
                        has_nf,
                        gpa_z_in[k],
                        _apply_nap_gamma_decay(new_gpa_z[k], g_dec, g_thr),
                    )

    if cfg.enable_s3_equiv:
        proj_p = project_s3_equiv_params(new_params)
        new_params = {k: jnp.where(has_nf, params[k], proj_p[k]) for k in new_params}
        if new_gpa_z is not None and gpa_z_in is not None:
            proj_z = project_s3_equiv_params(new_gpa_z)
            new_gpa_z = {k: jnp.where(has_nf, gpa_z_in[k], proj_z[k]) for k in new_gpa_z}

    new_opt = OptState(
        step=step_new,
        muon_m=new_muon_m,
        adam_m=new_adam_m,
        adam_v=new_adam_v,
        hyperball_r=new_hyperball_r,
        gpa_z=new_gpa_z,
    )
    metrics = OptMetrics(
        grad_norm_total=gn_total,
        grad_norm_region_a=jnp.sqrt(jnp.maximum(sum_sq_a, 0.0)),
        grad_norm_region_b=jnp.sqrt(jnp.maximum(sum_sq_b, 0.0)),
        nonfinite=has_nf,
    )
    return new_params, new_opt, metrics


def edm2_sigma_rel_to_gamma(sigma_rel: float) -> float:
    """Solve EDM2 power-EMA exponent gamma > 0 from relative width sigma_rel (arXiv:2312.02696).

    Solves sigma_rel^2 = (gamma + 1) / ((gamma + 2)^2 * (gamma + 3)) via 64-iteration bisection
    on [0.0, 1e6]. The RHS decreases strictly from 1/12 at gamma = 0 toward 0.
    """
    s = float(sigma_rel)
    if s <= 0.0:
        raise ValueError(f"sigma_rel must be > 0.0, got {sigma_rel!r}")
    target = s * s
    if s >= math.sqrt(1.0 / 12.0) or target >= (1.0 / 12.0):
        return 0.0
    lo = 0.0
    hi = 1.0e6
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        val = (mid + 1.0) / (((mid + 2.0) ** 2) * (mid + 3.0))
        if val > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def edm2_power_ema_beta(step: int, gamma: float) -> float:
    """Return EDM2 power-function EMA decay beta_t = (1 - 1/t)^(gamma + 1) (arXiv:2312.02696)."""
    t = max(1, int(step))
    if t <= 1:
        return 0.0
    return float((1.0 - 1.0 / float(t)) ** (float(gamma) + 1.0))


def update_ema(
    ema_params: ParamsDict,
    master_params: ParamsDict,
    beta: float | jax.Array,
) -> ParamsDict:
    """Exact FP32 EMA update: theta_ema <- beta * theta_ema + (1 - beta) * theta_master."""
    b = jnp.asarray(beta, dtype=jnp.float32)
    one_m = jnp.float32(1.0) - b
    return jax.tree.map(lambda e, m: b * e + one_m * m, ema_params, master_params)


# Exact Commit-E Schedules (v72_rl_trainer.cu:933-965, 1450-1486)


def scheduled_lr(
    base_lr: float,
    min_ratio: float,
    step: int,
    warmup: int,
    total: int,
    *,
    schedule_mode: str = "cosine",
    power: float = 0.5,
    wsd_stable_frac: float = 0.82,
) -> float:
    if warmup > 0 and step <= warmup:
        return base_lr * (float(step) / float(warmup))
    mr = max(0.0, min(1.0, float(min_ratio)))
    if mr >= 0.9999:
        return base_lr
    if schedule_mode == "powerlaw":
        g0 = max(1, int(warmup))
        ratio = (float(g0) / float(max(int(step), g0))) ** float(power)
        return max(base_lr * mr, base_lr * ratio)
    if schedule_mode == "wsd":
        # Stage-relative Warmup-Stable-Decay (P2-08, arXiv:2602.06797): hold peak LR through wsd_stable_frac.
        eff_span = max(1, int(total) - int(warmup))
        sf = min(1.0, max(0.0, float(wsd_stable_frac)))
        decay_start = int(warmup) + round(sf * float(eff_span))
        if int(step) <= decay_start:
            return base_lr
        decay_len = max(1, int(total) - decay_start)
        tau_d = min(1.0, float(int(step) - decay_start) / float(decay_len))
        return base_lr * (mr + (1.0 - mr) * 0.5 * (1.0 + math.cos(math.pi * tau_d)))
    if schedule_mode != "cosine":
        raise ValueError(
            f"Unknown schedule_mode {schedule_mode!r}; expected 'cosine', 'powerlaw', or 'wsd'"
        )
    tau = min(1.0, float(max(0, step - warmup)) / float(max(1, total - warmup)))
    return base_lr * (mr + (1.0 - mr) * 0.5 * (1.0 + math.cos(math.pi * tau)))


def scheduled_kl_unif(
    kl_start: float,
    kl_end: float,
    step: int,
    warmup: int,
    total: int,
    *,
    schedule_mode: str = "cosine",
    power: float = 0.3,
) -> float:
    if kl_end < 0.0:
        return max(0.0, kl_start)
    if schedule_mode == "powerlaw":
        g0 = max(1, int(warmup))
        ks = max(0.0, float(kl_start))
        ke = max(0.0, float(kl_end))
        ratio = (float(g0) / float(max(int(step), g0))) ** float(power)
        return max(ke, ks * ratio)
    if schedule_mode == "wsd":
        tau_e = min(1.0, float(max(0, step - 1)) / float(max(1, total - 1)))
        cos_e = 0.5 * (1.0 + math.cos(math.pi * tau_e))
        return kl_end + (kl_start - kl_end) * cos_e
    if schedule_mode != "cosine":
        raise ValueError(
            f"Unknown schedule_mode {schedule_mode!r}; expected 'cosine', 'powerlaw', or 'wsd'"
        )
    tau_e = min(1.0, float(max(0, step - 1)) / float(max(1, total - 1)))
    cos_e = 0.5 * (1.0 + math.cos(math.pi * tau_e))
    return kl_end + (kl_start - kl_end) * cos_e


def scheduled_kl_ema_beta(
    rl_cfg: V72RlConfig,
    *,
    rl_gen: int,
    critic_only: bool,
    cos_e: float = 1.0,
    kickstart_beta: float = 0.0,
) -> float:
    """Single source of truth for scheduled KL-anchor weight alpha(gen).

    Supports v8 power-law ``kl_ema_g0 > 0`` decay ``alpha_0 / (1 + g_post / g_0)^p`` (with
    ``g_post = max(0, rl_gen - lr_warmup_gens)`` or ``max(0, rl_gen - 1)`` when
    ``lr_warmup_gens <= 0``, holding peak ``alpha_0`` while ``critic_only=True``), legacy
    ``kl_ema_power > 0``, cosine ``kl_ema_end >= 0``, constant fallback, and optional
    kickstarting suppression.
    """
    kl_ema_end = float(getattr(rl_cfg, "kl_ema_end", -1.0))
    kl_ema_power = float(getattr(rl_cfg, "kl_ema_power", 0.0))
    kl_ema_g0 = float(getattr(rl_cfg, "kl_ema_g0", 0.0))
    kl_ema_start = float(rl_cfg.kl_ema_beta)
    w_ref = max(1, int(rl_cfg.lr_warmup_gens))
    if kl_ema_g0 > 0.0 and kl_ema_power > 0.0:
        if kl_ema_start <= 0.0:
            kl_ema_cur = 0.0
        elif critic_only:
            kl_ema_cur = kl_ema_start
        else:
            lr_w = int(rl_cfg.lr_warmup_gens)
            g_post = max(0, int(rl_gen) - lr_w) if lr_w > 0 else max(0, int(rl_gen) - 1)
            kl_ema_cur = max(
                max(0.0, kl_ema_end),
                kl_ema_start / ((1.0 + float(g_post) / kl_ema_g0) ** kl_ema_power),
            )
    elif kl_ema_power > 0.0:
        if kl_ema_start <= 0.0:
            kl_ema_cur = 0.0
        else:
            r_ema = (
                (float(w_ref) / float(rl_gen)) ** kl_ema_power
                if (not critic_only) and (int(rl_gen) > w_ref)
                else 1.0
            )
            kl_ema_cur = max(max(0.0, kl_ema_end), kl_ema_start * r_ema)
    elif kl_ema_end >= 0.0:
        kl_ema_cur = max(0.0, kl_ema_end + (kl_ema_start - kl_ema_end) * float(cos_e))
    else:
        kl_ema_cur = max(0.0, kl_ema_start)

    ks_beta_start = float(getattr(rl_cfg, "kickstart_beta_start", 0.0))
    if (
        bool(getattr(rl_cfg, "kickstart_suppress_kl_ema", True))
        and (ks_beta_start > 0.0)
        and (float(kickstart_beta) > 0.0)
    ):
        ks_frac = min(1.0, max(0.0, float(kickstart_beta) / ks_beta_start))
        kl_ema_cur = kl_ema_cur * (1.0 - ks_frac)
    return float(kl_ema_cur)


def generation_schedule(
    gen: int,
    rl_cfg: V72RlConfig,
    *,
    gpa_flat_lr: bool = True,
) -> dict[str, float | bool | int]:
    """Exact 1-indexed stage-relative generation schedule (P2-08 WSD + Commit-E critic warmup + anneals).

    When Smooth GPA (`actor_gpa_mu_x > 0` and `actor_gpa_mu_y > 0`) is active on the actor and
    `gpa_flat_lr=True`, the actor holds flat peak LR after linear warmup (Schedule-Free GPA avoids
    compounding WSD/cosine/power-law cooldown on top of primal averaging), while the critic keeps
    its normal schedule. Pass `gpa_flat_lr=False` to explicitly opt into compounding actor LR decay.
    """
    stage_start = int(getattr(rl_cfg, "stage_start_gen", 0))
    stage_target = int(getattr(rl_cfg, "stage_target_gens", 0))
    eff_gen = max(1, int(gen) - stage_start) if stage_start > 0 else int(gen)
    eff_total = stage_target if stage_target > 0 else max(1, int(rl_cfg.gens) - stage_start)
    wsd_sf = float(getattr(rl_cfg, "wsd_stable_frac", 0.82))

    g_cw = rl_cfg.critic_warmup_gens
    critic_only = eff_gen <= g_cw
    rl_gen = max(1, eff_gen - g_cw)
    g_rl = max(1, eff_total - g_cw)
    sched_mode = rl_cfg.schedule_mode

    actor_gpa_active = bool(
        float(getattr(rl_cfg, "actor_gpa_mu_x", 0.0)) > 0.0
        and float(getattr(rl_cfg, "actor_gpa_mu_y", 0.0)) > 0.0
    )
    eff_actor_min_ratio = 1.0 if (actor_gpa_active and gpa_flat_lr) else rl_cfg.lr_min_ratio
    actor_lr = scheduled_lr(
        rl_cfg.actor_lr,
        eff_actor_min_ratio,
        rl_gen,
        rl_cfg.lr_warmup_gens,
        g_rl,
        schedule_mode=sched_mode,
        power=rl_cfg.lr_power,
        wsd_stable_frac=wsd_sf,
    )

    # Commit-E independent critic warmup clock + continuous VRPO v2 two-timescale critic LR
    # (1:1 parity with CUDA v72_rl_trainer.cu:3987-3999 — eliminates +262%..+394% jump at rl_gen == lr_warmup_gens + 1!)
    w_crit = min(g_cw, max(1, rl_cfg.lr_warmup_gens)) if g_cw > 0 else rl_cfg.lr_warmup_gens
    actor_lr_ratio = (
        min(1.0, max(0.0, actor_lr / max(rl_cfg.actor_lr, 1.0e-12)))
        if (not critic_only and rl_gen > rl_cfg.lr_warmup_gens)
        else 1.0
    )
    if critic_only and rl_cfg.critic_warmup_lr > 0.0:
        critic_lr = rl_cfg.critic_warmup_lr
    else:
        critic_base_sched = scheduled_lr(
            rl_cfg.critic_lr,
            rl_cfg.lr_min_ratio,
            eff_gen,
            w_crit,
            eff_total,
            schedule_mode=sched_mode,
            power=rl_cfg.lr_power,
            wsd_stable_frac=wsd_sf,
        )
        if (
            rl_cfg.critic_lr_exp > 0.0
            and abs(float(rl_cfg.critic_lr_exp) - 1.0) > 1.0e-4
            and eff_gen > w_crit
            and rl_cfg.critic_lr > 0.0
        ):
            critic_ratio = min(1.0, max(1.0e-6, critic_base_sched / rl_cfg.critic_lr))
            critic_lr = rl_cfg.critic_lr * (critic_ratio ** float(rl_cfg.critic_lr_exp))
        else:
            critic_lr = critic_base_sched

    w_ref = max(1, int(rl_cfg.lr_warmup_gens))
    clip_power = float(getattr(rl_cfg, "clip_power", 0.0))
    clip_min = float(getattr(rl_cfg, "clip_min", 0.015))
    if clip_power > 0.0:
        if (not critic_only) and (rl_gen > w_ref):
            clip_ratio = min(1.0, max(0.0, (float(w_ref) / float(rl_gen)) ** clip_power))
        else:
            clip_ratio = 1.0
        eff_clip_lo = max(clip_min, float(rl_cfg.clip_lo) * clip_ratio)
        eff_clip_hi = max(clip_min, float(rl_cfg.clip_hi) * clip_ratio)
    elif rl_cfg.decay_clip and (not critic_only) and (rl_gen > rl_cfg.lr_warmup_gens):
        eff_clip_lo = max(clip_min, float(rl_cfg.clip_lo) * actor_lr_ratio)
        eff_clip_hi = max(clip_min, float(rl_cfg.clip_hi) * actor_lr_ratio)
    else:
        eff_clip_lo = float(rl_cfg.clip_lo)
        eff_clip_hi = float(rl_cfg.clip_hi)

    # Entropy scale (cosine), kl_unif (cosine or power-law), and optional kl_ema / fwd-KL anneals
    tau_e = min(1.0, float(max(0, rl_gen - 1)) / float(max(1, g_rl - 1)))
    cos_e = 0.5 * (1.0 + math.cos(math.pi * tau_e))
    if rl_cfg.ent_scale_end < 0.0:
        ent_scale = max(0.0, rl_cfg.ent_scale_start)
    else:
        ent_scale = rl_cfg.ent_scale_end + (rl_cfg.ent_scale_start - rl_cfg.ent_scale_end) * cos_e

    kl_unif = scheduled_kl_unif(
        rl_cfg.kl_unif_beta,
        rl_cfg.kl_unif_end,
        rl_gen,
        rl_cfg.lr_warmup_gens,
        g_rl,
        schedule_mode=sched_mode,
        power=rl_cfg.kl_unif_power,
    )

    fwd_scale_end = float(getattr(rl_cfg, "kl_unif_fwd_scale_end", 1.0))
    if abs(fwd_scale_end - 1.0) <= 1.0e-12:
        kl_unif_fwd_scale = 1.0
    elif float(rl_cfg.kl_unif_power) > 0.0 and fwd_scale_end < 1.0:
        r_fwd = (
            (float(w_ref) / float(rl_gen)) ** float(rl_cfg.kl_unif_power)
            if (not critic_only) and (rl_gen > w_ref)
            else 1.0
        )
        kl_unif_fwd_scale = max(fwd_scale_end, r_fwd)
    else:
        kl_unif_fwd_scale = max(0.0, fwd_scale_end + (1.0 - fwd_scale_end) * cos_e)

    # Online Forward-KL Kickstarting beta schedule + single-source kl_ema schedule
    ks_ckpt = str(getattr(rl_cfg, "kickstart_teacher_ckpt", "") or "").strip()
    ks_beta_start = float(getattr(rl_cfg, "kickstart_beta_start", 0.0))
    ks_decay_gens = int(getattr(rl_cfg, "kickstart_decay_gens", 0))
    ks_sched = str(getattr(rl_cfg, "kickstart_schedule", "linear")).strip().lower()
    if (
        (not ks_ckpt)
        or (ks_beta_start <= 0.0)
        or (ks_decay_gens <= 0)
        or critic_only
        or (rl_gen > ks_decay_gens)
    ):
        kickstart_beta = 0.0
    else:
        ks_frac_t = float(rl_gen - 1) / float(ks_decay_gens)
        if ks_sched == "cosine":
            kickstart_beta = 0.5 * ks_beta_start * (1.0 + math.cos(math.pi * ks_frac_t))
        else:
            kickstart_beta = ks_beta_start * (1.0 - ks_frac_t)
        kickstart_beta = max(0.0, kickstart_beta)

    kl_ema_cur = scheduled_kl_ema_beta(
        rl_cfg,
        rl_gen=rl_gen,
        critic_only=critic_only,
        cos_e=cos_e,
        kickstart_beta=kickstart_beta,
    )

    reading_w_start = max(0.0, float(getattr(rl_cfg, "reading_target_weight", 0.0)))
    reading_w_end = float(getattr(rl_cfg, "reading_target_end", -1.0))
    if reading_w_end >= 0.0:
        reading_w_cur = max(0.0, reading_w_end + (reading_w_start - reading_w_end) * cos_e)
    else:
        reading_w_cur = reading_w_start

    # VC-PPO Decoupled-GAE inter-kyoku lambda linear anneal (clamped <= gae_lambda so c_inter <= 1)
    lam_intra = float(rl_cfg.gae_lambda)
    lam_inter_s = min(lam_intra, float(getattr(rl_cfg, "gae_lam_inter_start", lam_intra)))
    lam_inter_e = min(lam_intra, float(getattr(rl_cfg, "gae_lam_inter_end", lam_intra)))
    anneal_li = int(getattr(rl_cfg, "gae_lam_inter_anneal_gens", 320))
    if abs(lam_inter_s - lam_inter_e) <= 1.0e-7 or anneal_li <= 0:
        gae_lam_inter = lam_inter_e
    else:
        frac_li = min(1.0, float(max(0, eff_gen - 1)) / float(max(1, anneal_li - 1)))
        gae_lam_inter = lam_inter_s + frac_li * (lam_inter_e - lam_inter_s)

    # Pion warmup handoff & delayed Soft-Hyperball phase flags
    eff_mode = resolve_opt_mode(rl_cfg)
    pion_start = int(getattr(rl_cfg, "pion_start_gen", 0))
    hb_start = int(getattr(rl_cfg, "hyperball_start_gen", 0))
    pion_active = (eff_mode == "pion") and (eff_gen > pion_start)
    if eff_mode == "pion" and pion_start > 0 and eff_gen > pion_start:
        pion_ramp = min(1.0, float(eff_gen - pion_start) / 20.0)
    else:
        pion_ramp = 1.0
    hb_active = bool(rl_cfg.enable_hyperball) and (eff_gen > hb_start)

    # alpha_q linear ramp
    if critic_only:
        alpha_q = 0.0
    else:
        f_a = (
            min(1.0, float(rl_gen - 1) / float(rl_cfg.alpha_q_warmup_gens))
            if rl_cfg.alpha_q_warmup_gens > 0
            else 1.0
        )
        alpha_q = rl_cfg.alpha_q_start + f_a * (rl_cfg.alpha_q_end - rl_cfg.alpha_q_start)

    eff_privq_ema = min(rl_cfg.privq_ema_beta, 0.90) if critic_only else rl_cfg.privq_ema_beta
    v73_lr_mult_cur = v73_new_layer_lr_mult_for_gen(eff_gen, rl_cfg)
    ema_b_start = float(getattr(rl_cfg, "ema_beta_start", -1.0))
    ema_b_end = float(rl_cfg.ema_beta)
    ema_b_ramp = int(getattr(rl_cfg, "ema_beta_ramp_gens", 640))
    if ema_b_start >= 0.0:
        if ema_b_ramp <= 1:
            actor_ema_beta = ema_b_end
        else:
            frac_eb = min(1.0, float(max(0, rl_gen - 1)) / float(ema_b_ramp - 1))
            actor_ema_beta = ema_b_start + frac_eb * (ema_b_end - ema_b_start)
    else:
        actor_ema_beta = ema_b_end
    return {
        "critic_only": critic_only,
        "rl_gen": rl_gen,
        "stage_gen": eff_gen,
        "actor_lr": actor_lr,
        "critic_lr": critic_lr,
        "ent_scale": ent_scale,
        "kl_unif": kl_unif,
        "kl_unif_fwd_scale": kl_unif_fwd_scale,
        "kl_ema_beta": kl_ema_cur,
        "reading_target_weight": reading_w_cur,
        "gae_lam_inter": gae_lam_inter,
        "pion_active": pion_active,
        "pion_ramp": pion_ramp,
        "hb_active": hb_active,
        "alpha_q": alpha_q,
        "eff_privq_ema": eff_privq_ema,
        "actor_ema_beta": actor_ema_beta,
        "clip_lo": eff_clip_lo,
        "clip_hi": eff_clip_hi,
        "v73_new_layer_lr_mult": v73_lr_mult_cur,
        "kickstart_beta": float(kickstart_beta),
    }
