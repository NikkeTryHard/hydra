"""Shared optimizer key predicates, state containers, initialization, and leaf utilities."""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from ..config import V72ModelConfig, V72RlConfig
from ..safetensors_io import RETRO_RESIDUAL_KEYS, ParamsDict, muon_slice_map

_V73_REGION_B_KEYS: tuple[str, ...] = (
    "stem.w_ext",
    "scorer.chi_geom_emb",
    "scorer.w_cand_feat",
    *RETRO_RESIDUAL_KEYS,
)


def is_simbav2_row_unit(key: str) -> bool:
    """Return True for SimBaV2 unit-sphere row-normalized weights (strictly exempt from WD & L2-Init)."""
    return key in ("critic.w_sb1", "critic.w_sb2")


def _is_belief_key(key: str) -> bool:
    """Return True for auxiliary belief-head parameters."""
    return key.startswith("belief.")


def _is_zero_grad_wd_gated_key(key: str) -> bool:
    """Return True for head parameters whose WD/L2-Init gate on nonzero grad.

    Protects frozen belief heads during RL (when b1/b2 weights are 0), unused Actor
    ValueHead/CandTarget (`critic.*`, `cand_target.*`) and PrivQ HL-Gauss weights, and
    untrained PrivQ `scorer.*` weights during Pure-V BC/RL (exact 0.0 gradient).
    """
    return key.startswith(("belief.", "scorer.", "critic.", "cand_target."))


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


def _simbav2_row_l2_proj(w: jax.Array, eps: float = 1.0e-6) -> jax.Array:
    """Exact per-row unit-sphere L2 projection on critic.w_sb1/2 (v8_simbav2_hlgauss.cu:197-243)."""
    return w * lax.rsqrt(jnp.sum(w * w, axis=-1, keepdims=True) + eps)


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


def scale_lr(lr: jax.Array, key_lr_mults: dict[str, float | jax.Array] | None, k: str) -> jax.Array:
    m = key_lr_mults.get(k, 1.0) if key_lr_mults is not None else 1.0
    if isinstance(m, jax.Array):
        return lr * m.astype(jnp.float32)
    if abs(float(m) - 1.0) > 1.0e-7:
        return lr * jnp.float32(m)
    return lr


def apply_l2_init_decay(
    new_params: ParamsDict,
    base_params: ParamsDict,
    clipped_grads: ParamsDict,
    l2_init_params: ParamsDict,
    keys: list[str],
    *,
    lr: jax.Array,
    key_lr_mults: dict[str, float | jax.Array] | None,
    l2_wd_j: jax.Array,
    has_nf: jax.Array,
    skip_draw_cv37: bool = False,
) -> None:
    for k in keys:
        if not (
            param_allows_wd(k)
            and (not is_simbav2_row_unit(k))
            and (not (skip_draw_cv37 and k.startswith("draw_cv37.")))
            and (k in l2_init_params)
        ):
            continue
        lr_k = scale_lr(lr, key_lr_mults, k)
        w_old_f = base_params[k].astype(jnp.float32)
        w_init_f = l2_init_params[k].astype(jnp.float32)
        l2_step = (lr_k * l2_wd_j) * (w_old_f - w_init_f)
        if _is_zero_grad_wd_gated_key(k):
            l2_step = jnp.where(jnp.any(clipped_grads[k] != 0.0), l2_step, jnp.float32(0.0))
        w_dec = new_params[k].astype(jnp.float32) - l2_step
        new_params[k] = jnp.where(has_nf, base_params[k], w_dec.astype(base_params[k].dtype))
