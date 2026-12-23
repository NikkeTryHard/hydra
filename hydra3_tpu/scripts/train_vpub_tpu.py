"""Path C4 Frozen-Backbone Actor `V_pub` Trainer on TPU v6e-1 (~12 min).

Trains ONLY the 11 existing `critic.*` ValueHead tensors (`1,594,407` params on `21m`:
`critic.pma_seeds`, `critic.w_in/b_in`, `critic.w_sb1/w_sb2/alpha_sb1/alpha_sb2`,
`critic.w_rank4/b_rank4`, `critic.w_hlgauss/b_hlgauss`) on top of `jax.lax.stop_gradient`
frozen Actor representations over full-hanchan mixed-opponent Hero turns.

Guarantees `max|Delta policy_logit| == 0.0` (all non-`critic.*` policy/backbone/belief
tensors bit-identical to `--actor-ckpt`) before saving `--out-ckpt`.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import signal
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    CAND_FEAT_COLS_V73,
    MAX_EVENTS_V72,
    MAX_EVENTS_V73,
    PUBLIC_WIRE_WIDTH,
    SCORE_UNIT_PTS,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    WIRE_VERSION_V72,
    WIRE_VERSION_V73,
    V72ModelConfig,
    detect_tpu_kernel_config,
    infer_model_cfg_from_ckpt,
    payoff_vector,
    supports_vertical_vmem_backbone,
)
from hydra3_tpu.eval_tpu import eval_infer_params_to_dict, pack_eval_infer_params
from hydra3_tpu.kernels.dispatch import make_kernel_ops
from hydra3_tpu.model import (
    ParamsDict,
    forward_model,
    value_head_forward,
    value_head_forward_sb,
)
from hydra3_tpu.optim import (
    _cautious_adamw_update,
    _simbav2_row_l2_proj,
    update_ema,
)
from hydra3_tpu.rl_loss import (
    rank4_soft_ce_loss,
    sample_gumbel_actions_dense_bk,
)
from hydra3_tpu.safetensors_io import (
    count_params,
    get_git_sha,
    init_model_params,
    load_safetensors_metadata,
    load_safetensors_params,
    params_to_numpy_f32,
    save_safetensors_numpy,
)
from jax import lax
from safetensors import safe_open as st_safe_open

FORBIDDEN_EVAL_SEEDS: frozenset[int] = frozenset((81000, 91000))

VPUB_HL_GAUSS_MIN: float = -45000.0
VPUB_HL_GAUSS_MAX: float = 45000.0
VPUB_HL_GAUSS_SIGMA: float = 3000.0


def vpub_hlgauss_target_probs(
    targets: jax.Array,
    *,
    n_bins: int = 21,
    v_min: float = VPUB_HL_GAUSS_MIN,
    v_max: float = VPUB_HL_GAUSS_MAX,
    sigma: float = VPUB_HL_GAUSS_SIGMA,
) -> jax.Array:
    """Truncated-Gaussian HL-Gauss target probs widened for remaining-hanchan score deltas."""
    edges = jnp.linspace(float(v_min), float(v_max), int(n_bins) + 1, dtype=jnp.float32)
    y = jnp.clip(targets.astype(jnp.float32), jnp.float32(v_min), jnp.float32(v_max))[:, None]
    inv_s = jnp.float32((1.0 / math.sqrt(2.0)) / max(float(sigma), 1.0e-6))
    phi = jnp.float32(0.5) * (jnp.float32(1.0) + lax.erf((edges[None, :] - y) * inv_s))
    denom = jnp.maximum(phi[:, -1:] - phi[:, :1], jnp.float32(1.0e-7))
    return jnp.maximum(phi[:, 1:] - phi[:, :-1], jnp.float32(0.0)) / denom


def vpub_hlgauss_ce_loss(
    logits: jax.Array,
    targets: jax.Array,
    *,
    v_min: float = VPUB_HL_GAUSS_MIN,
    v_max: float = VPUB_HL_GAUSS_MAX,
    sigma: float = VPUB_HL_GAUSS_SIGMA,
) -> jax.Array:
    """Mean 21-bin HL-Gauss CE over remaining-hanchan score deltas (`[-45000, +45000]`)."""
    p_tgt = vpub_hlgauss_target_probs(
        targets, n_bins=int(logits.shape[-1]), v_min=v_min, v_max=v_max, sigma=sigma
    )
    log_p = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
    return jnp.mean(-jnp.sum(p_tgt * log_p, axis=-1))


VPUB_CRITIC_KEYS: tuple[str, ...] = (
    "critic.pma_seeds",
    "critic.w_in",
    "critic.b_in",
    "critic.w_sb1",
    "critic.alpha_sb1",
    "critic.w_sb2",
    "critic.alpha_sb2",
    "critic.w_rank4",
    "critic.b_rank4",
    "critic.w_hlgauss",
    "critic.b_hlgauss",
)
_VPUB_CRITIC_KEY_SET: frozenset[str] = frozenset(VPUB_CRITIC_KEYS)


class VPubOptState(NamedTuple):
    """AdamW optimizer state restricted strictly to the 11 `critic.*` tensors."""

    step: jax.Array
    adam_m: ParamsDict
    adam_v: ParamsDict


def extract_critic_params(actor_params: ParamsDict) -> ParamsDict:
    """Return a dict containing ONLY the 11 `critic.*` ValueHead tensors."""
    missing = [k for k in VPUB_CRITIC_KEYS if k not in actor_params]
    if missing:
        raise KeyError(f"Actor params missing required critic.* keys: {missing}")
    return {k: actor_params[k] for k in VPUB_CRITIC_KEYS}


def merge_critic_params(frozen_actor_params: ParamsDict, critic_params: ParamsDict) -> ParamsDict:
    """Merge trained `critic.*` tensors back into frozen Actor params without touching policy keys."""
    out = dict(frozen_actor_params)
    for k in VPUB_CRITIC_KEYS:
        if k not in critic_params:
            raise KeyError(f"Missing critic key {k!r} in critic_params")
        out[k] = critic_params[k]
    return out


def init_vpub_opt_state(actor_or_critic_params: ParamsDict) -> VPubOptState:
    """Initialize FP32 AdamW moment buffers for the 11 `critic.*` tensors only."""
    c_params = extract_critic_params(actor_or_critic_params)
    return VPubOptState(
        step=jnp.int32(0),
        adam_m={k: jnp.zeros_like(v, dtype=jnp.float32) for k, v in c_params.items()},
        adam_v={k: jnp.zeros_like(v, dtype=jnp.float32) for k, v in c_params.items()},
    )


def project_critic_simbav2(critic_params: ParamsDict, rms_eps: float = 1.0e-6) -> ParamsDict:
    """Project SimBaV2 `critic.w_sb1` and `critic.w_sb2` rows onto the unit L2 sphere."""
    out = dict(critic_params)
    for sb_key in ("critic.w_sb1", "critic.w_sb2"):
        if sb_key in out:
            out[sb_key] = _simbav2_row_l2_proj(out[sb_key], eps=rms_eps)
    return out


def cosine_lr(
    step: int,
    *,
    total_steps: int,
    warmup_steps: int,
    peak_lr: float,
    min_lr: float,
) -> float:
    """Linear warmup over `1..warmup_steps`, then cosine decay to `min_lr`."""
    if warmup_steps > 0 and step <= warmup_steps:
        return float(peak_lr) * (float(max(1, step)) / float(warmup_steps))
    denom = max(1, int(total_steps) - int(warmup_steps))
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return float(min_lr) + 0.5 * (float(peak_lr) - float(min_lr)) * (1.0 + math.cos(math.pi * prog))


def _as_bf16_opt(arr: jax.Array | None) -> jax.Array | None:
    if arr is None:
        return None
    return (
        lax.bitcast_convert_type(arr, jnp.bfloat16)
        if arr.dtype == jnp.uint16
        else arr.astype(jnp.bfloat16)
    )


def vpub_encode_frozen(
    frozen_actor_params: ParamsDict,
    cfg: V72ModelConfig,
    tok_pub_u16: jax.Array,
    events_u32: jax.Array,
    event_lens: jax.Array,
    *,
    tok_ext_u16: jax.Array | None = None,
    kernel_ops: dict[str, Any] | None = None,
) -> tuple[jax.Array, int]:
    """Run frozen Actor backbone with `lax.stop_gradient` -> `(encoded_or_enc_sb, orig_b)`."""
    orig_b = int(tok_pub_u16.shape[0])
    tok_bf16 = (
        lax.bitcast_convert_type(tok_pub_u16, jnp.bfloat16)
        if tok_pub_u16.dtype == jnp.uint16
        else tok_pub_u16.astype(jnp.bfloat16)
    )
    out = forward_model(
        frozen_actor_params,
        cfg,
        tok_bf16,
        tokens_ext_bf16=_as_bf16_opt(tok_ext_u16),
        events_u32=events_u32,
        event_lens=event_lens,
        skip_value_head=True,
        skip_belief_heads=True,
        kernel_ops=kernel_ops,
    )
    return lax.stop_gradient(out.encoded), orig_b


def vpub_value_head_forward(
    critic_params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array,
    orig_b: int,
) -> tuple[jax.Array, jax.Array]:
    """Dispatch ValueHead over either `[B, 39, W]` or zero-copy 3-game `[n_sb, 128, W]`."""
    if encoded.shape[1] == 128:
        return value_head_forward_sb(critic_params, cfg, encoded, orig_b, use_pallas=False)
    return value_head_forward(critic_params, cfg, encoded)


def vpub_loss_from_encoded(
    critic_params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array,
    orig_b: int,
    rel_ranks: jax.Array,  # [B, 4] int8/int32 in 0..3
    rel_scores: jax.Array,  # [B, 4] f32 remaining hanchan score delta (pts)
    u4: jax.Array,  # [4] f32 arena payoff vector
    *,
    hlgauss_weight: float = 0.25,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Compute 4-seat `rank4` CE + Hero `hlgauss` score CE on stop-gradient backbone features."""
    enc_sg = lax.stop_gradient(encoded)
    rank4_logits, hlgauss_logits = vpub_value_head_forward(critic_params, cfg, enc_sg, orig_b)
    rel_rk_i32 = jnp.clip(rel_ranks.astype(jnp.int32), 0, 3)
    rank4_onehot = jax.nn.one_hot(rel_rk_i32, 4, dtype=jnp.float32)  # [B, 4, 4]

    l_rank4 = rank4_soft_ce_loss(rank4_logits, rank4_onehot)
    hero_logp = jax.nn.log_softmax(rank4_logits[:, 0, :].astype(jnp.float32), axis=-1)
    l_hero_rank4 = -jnp.mean(jnp.sum(rank4_onehot[:, 0, :] * hero_logp, axis=-1))

    hlg_tgt = rel_scores[:, 0].astype(jnp.float32)
    l_hlgauss = vpub_hlgauss_ce_loss(
        hlgauss_logits,
        hlg_tgt,
        v_min=VPUB_HL_GAUSS_MIN,
        v_max=VPUB_HL_GAUSS_MAX,
        sigma=VPUB_HL_GAUSS_SIGMA,
    )

    total_loss = l_rank4 + jnp.float32(hlgauss_weight) * l_hlgauss

    u4_f = u4.astype(jnp.float32)
    p_hero = jax.nn.softmax(rank4_logits[:, 0, :].astype(jnp.float32), axis=-1)
    v_pred = jnp.sum(p_hero * u4_f[None, :], axis=-1)
    v_true = u4_f[rel_rk_i32[:, 0]]
    util_mse = jnp.mean((v_pred - v_true) ** 2)
    util_bias = jnp.mean(v_pred - v_true)

    aux = {
        "loss_total": total_loss,
        "rank4_ce": l_rank4,
        "hero_rank4_ce": l_hero_rank4,
        "hlgauss_ce": l_hlgauss,
        "util_mse": util_mse,
        "util_bias": util_bias,
    }
    return total_loss, aux


def vpub_critic_step_from_encoded(
    critic_params: ParamsDict,
    opt_state: VPubOptState,
    cfg: V72ModelConfig,
    encoded: jax.Array,
    orig_b: int,
    rel_ranks: jax.Array,
    rel_scores: jax.Array,
    u4: jax.Array,
    *,
    lr: jax.Array,
    wd: float = 0.01,
    hlgauss_weight: float = 0.25,
    max_grad_norm: float = 1.0,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1.0e-8,
) -> tuple[ParamsDict, VPubOptState, dict[str, jax.Array]]:
    """Run one AdamW + SimBaV2 unit-sphere projection step on the 11 `critic.*` tensors ONLY."""
    (_, aux), grads = jax.value_and_grad(
        lambda cp: vpub_loss_from_encoded(
            cp,
            cfg,
            encoded,
            orig_b,
            rel_ranks,
            rel_scores,
            u4,
            hlgauss_weight=hlgauss_weight,
        ),
        has_aux=True,
    )(critic_params)

    sum_sq = jnp.float32(0.0)
    has_nf = jnp.bool_(False)
    for g in grads.values():
        gf = g.astype(jnp.float32)
        has_nf = has_nf | (~jnp.all(jnp.isfinite(gf)))
        sum_sq = sum_sq + jnp.sum(gf * gf)
    has_nf = has_nf | (~jnp.isfinite(sum_sq))
    gn_total = jnp.sqrt(jnp.maximum(sum_sq, jnp.float32(0.0)))

    max_gn = float(max_grad_norm)
    clip_scale = jnp.where(
        has_nf,
        jnp.float32(0.0),
        jnp.where(
            (max_gn > 0.0) & (gn_total > max_gn) & (gn_total > 1.0e-12),
            jnp.float32(max_gn) / jnp.maximum(gn_total, jnp.float32(1.0e-12)),
            jnp.float32(1.0),
        ),
    )
    clipped_grads = {
        k: jnp.where(has_nf, jnp.float32(0.0), grads[k].astype(jnp.float32)) * clip_scale
        for k in VPUB_CRITIC_KEYS
    }

    step_cand = opt_state.step + jnp.int32(1)
    step_new = jnp.where(has_nf, opt_state.step, step_cand)
    t_f = jnp.maximum(step_cand, jnp.int32(1)).astype(jnp.float32)
    bc1_inv = jnp.float32(1.0) / (jnp.float32(1.0) - (jnp.float32(beta1) ** t_f))
    bc2_inv = jnp.float32(1.0) / (jnp.float32(1.0) - (jnp.float32(beta2) ** t_f))

    # Apply AdamW with WD strictly on param_allows_wd(k) keys (w_in, w_sb1, w_sb2, w_rank4, w_hlgauss).
    new_c, new_m, new_v = _cautious_adamw_update(
        critic_params,
        clipped_grads,
        opt_state.adam_m,
        opt_state.adam_v,
        list(VPUB_CRITIC_KEYS),
        lr=jnp.asarray(lr, dtype=jnp.float32),
        wd=float(wd),
        beta1=beta1,
        beta2=beta2,
        eps=eps,
        bc1_inv=bc1_inv,
        bc2_inv=bc2_inv,
        skip_nf=has_nf,
        cautious_mask=False,
        cautious_wd=False,
    )

    # Mandatory SimBaV2 per-row unit-sphere L2 renorm after each step (optim.py:858).
    for sb_key in ("critic.w_sb1", "critic.w_sb2"):
        if sb_key in new_c:
            new_c[sb_key] = jnp.where(
                has_nf,
                critic_params[sb_key],
                _simbav2_row_l2_proj(new_c[sb_key], eps=cfg.rms_eps),
            )

    aux["grad_norm"] = gn_total
    aux["nonfinite"] = has_nf.astype(jnp.float32)
    return new_c, VPubOptState(step=step_new, adam_m=new_m, adam_v=new_v), aux


def vpub_train_step(
    actor_params: ParamsDict,
    opt_state: VPubOptState,
    cfg: V72ModelConfig,
    batch: dict[str, jax.Array],
    u4: jax.Array,
    *,
    lr: jax.Array,
    wd: float = 0.01,
    hlgauss_weight: float = 0.25,
    max_grad_norm: float = 1.0,
    kernel_ops: dict[str, Any] | None = None,
) -> tuple[ParamsDict, VPubOptState, dict[str, jax.Array]]:
    """Full frozen-backbone `V_pub` update step: leaves ALL non-`critic.*` tensors bit-identical."""
    encoded, orig_b = vpub_encode_frozen(
        actor_params,
        cfg,
        batch["tok_pub_u16"],
        batch["events_u32"],
        batch["event_lens"],
        tok_ext_u16=batch.get("tok_ext_u16"),
        kernel_ops=kernel_ops,
    )
    critic_params = extract_critic_params(actor_params)
    new_critic, new_opt, aux = vpub_critic_step_from_encoded(
        critic_params,
        opt_state,
        cfg,
        encoded,
        orig_b,
        batch["rel_ranks"],
        batch["rel_scores"],
        u4,
        lr=lr,
        wd=wd,
        hlgauss_weight=hlgauss_weight,
        max_grad_norm=max_grad_norm,
    )
    return merge_critic_params(actor_params, new_critic), new_opt, aux


def verify_policy_bit_identical(
    base_actor_params: ParamsDict,
    merged_actor_params: ParamsDict,
    cfg: V72ModelConfig,
    *,
    sample_tok_u16: np.ndarray | None = None,
    sample_events_u32: np.ndarray | None = None,
    sample_event_lens: np.ndarray | None = None,
    sample_desc_bk: np.ndarray | None = None,
    sample_legal_counts: np.ndarray | None = None,
    sample_tok_ext_u16: np.ndarray | None = None,
    sample_cand_feat_u16: np.ndarray | None = None,
) -> float:
    """Assert 100% bit-exact weight & policy-logit identity on all non-`critic.*` tensors."""
    base_np = params_to_numpy_f32(base_actor_params)
    merged_np = params_to_numpy_f32(merged_actor_params)
    for k, v_base in base_np.items():
        if k in _VPUB_CRITIC_KEY_SET:
            continue
        if k not in merged_np:
            raise RuntimeError(f"Policy integrity check failed: missing key {k!r}")
        if not np.array_equal(v_base, merged_np[k]):
            max_w = float(np.max(np.abs(v_base - merged_np[k])))
            raise RuntimeError(
                f"Frozen-backbone violation: non-critic tensor {k!r} drifted (max_diff={max_w:.3e})"
            )

    if (
        sample_tok_u16 is not None
        and sample_events_u32 is not None
        and sample_event_lens is not None
    ):
        b = min(8, int(sample_tok_u16.shape[0]))
        if sample_desc_bk is not None and sample_legal_counts is not None:
            b = min(b, int(sample_desc_bk.shape[0]), int(sample_legal_counts.shape[0]))
        if sample_tok_ext_u16 is not None:
            b = min(b, int(sample_tok_ext_u16.shape[0]))
        if sample_cand_feat_u16 is not None:
            b = min(b, int(sample_cand_feat_u16.shape[0]))
        tok_j = jnp.asarray(sample_tok_u16[:b])
        ev_j = jnp.asarray(sample_events_u32[:b])
        el_j = jnp.asarray(sample_event_lens[:b])
        if sample_desc_bk is not None and sample_legal_counts is not None:
            desc_j = jnp.asarray(sample_desc_bk[:b])
            lc_j = jnp.asarray(sample_legal_counts[:b])
        else:
            desc_np = np.full((b, 32, 16), -1, dtype=np.int8)
            for k_i in range(4):
                desc_np[:, k_i, 0] = k_i
                desc_np[:, k_i, 1] = 1
                desc_np[:, k_i, 3] = k_i * 4
                desc_np[:, k_i, 7] = k_i * 4
            desc_j = jnp.asarray(desc_np)
            lc_j = jnp.full((b,), 4, dtype=jnp.int32)
    else:
        rng = np.random.default_rng(20261219)
        b = 4
        tok_f = rng.normal(0.0, 0.25, (b, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32)
        tok_j = lax.bitcast_convert_type(jnp.asarray(tok_f, dtype=jnp.bfloat16), jnp.uint16)
        ev_np = np.zeros((b, int(cfg.max_events)), dtype=np.uint32)
        ev_np[:, 0] = np.uint32((0 & 3) | (1 << 2) | (4 << 6) | (1 << 13))
        ev_j = jnp.asarray(ev_np)
        el_j = jnp.ones((b,), dtype=jnp.int32)
        desc_np = np.full((b, 32, 16), -1, dtype=np.int8)
        for k_i in range(4):
            desc_np[:, k_i, 0] = k_i
            desc_np[:, k_i, 1] = 1
            desc_np[:, k_i, 3] = k_i * 4
            desc_np[:, k_i, 7] = k_i * 4
        desc_j = jnp.asarray(desc_np)
        lc_j = jnp.full((b,), 4, dtype=jnp.int32)

    tok_ext_bf16: jax.Array | None = None
    cand_feat_bf16: jax.Array | None = None
    if sample_tok_ext_u16 is not None:
        tok_ext_bf16 = _as_bf16_opt(jnp.asarray(sample_tok_ext_u16[:b]))
    elif int(cfg.wire_version) >= WIRE_VERSION_V73:
        ext_f = (
            np.random.default_rng(20261220)
            .normal(0.0, 0.25, (b, SEQ_LEN, TOK_EXT_COLS_V73))
            .astype(np.float32)
        )
        tok_ext_bf16 = jnp.asarray(ext_f, dtype=jnp.bfloat16)

    if sample_cand_feat_u16 is not None:
        cand_feat_bf16 = _as_bf16_opt(jnp.asarray(sample_cand_feat_u16[:b]))
    elif int(cfg.wire_version) >= WIRE_VERSION_V73:
        cf_f = (
            np.random.default_rng(20261221)
            .normal(0.0, 0.25, (b, 32, CAND_FEAT_COLS_V73))
            .astype(np.float32)
        )
        cand_feat_bf16 = jnp.asarray(cf_f, dtype=jnp.bfloat16)

    p_base_clean = {k: v for k, v in base_actor_params.items() if not k.startswith("_")}
    p_merg_clean = {k: v for k, v in merged_actor_params.items() if not k.startswith("_")}
    out_base = forward_model(
        p_base_clean,
        cfg,
        tok_j,
        tokens_ext_bf16=tok_ext_bf16,
        events_u32=ev_j,
        event_lens=el_j,
        desc_bk=desc_j,
        cand_feat_bf16=cand_feat_bf16,
        legal_counts=lc_j,
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
        kernel_ops={},
    )
    out_merg = forward_model(
        p_merg_clean,
        cfg,
        tok_j,
        tokens_ext_bf16=tok_ext_bf16,
        events_u32=ev_j,
        event_lens=el_j,
        desc_bk=desc_j,
        cand_feat_bf16=cand_feat_bf16,
        legal_counts=lc_j,
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
        kernel_ops={},
    )
    assert out_base.action_logits is not None and out_merg.action_logits is not None
    lg_b = np.asarray(jax.device_get(out_base.action_logits), dtype=np.float32)
    lg_m = np.asarray(jax.device_get(out_merg.action_logits), dtype=np.float32)
    max_diff = float(np.max(np.abs(lg_b - lg_m)))
    if max_diff != 0.0:
        raise RuntimeError(
            f"Frozen-backbone policy logit check failed: max|Delta policy_logit|={max_diff:.6e} != 0.0"
        )
    return max_diff


def resolve_arch_from_ckpt(ckpt_path: str | Path, requested: str = "auto") -> str:
    """Detect or validate V72ModelConfig preset from checkpoint tensor keys, shapes, and metadata."""
    with st_safe_open(str(ckpt_path), framework="numpy") as f:
        ckpt_keys = list(f.keys())
        ckpt_shapes = {k: tuple(int(d) for d in f.get_slice(k).get_shape()) for k in ckpt_keys}
        ckpt_meta = dict(f.metadata() or {})
    cfg = infer_model_cfg_from_ckpt(
        ckpt_keys,
        ckpt_shapes,
        preset=str(requested or "auto").strip().lower() or "auto",
        is_priv_qcritic=("scorer.w_q_rank4" in ckpt_keys),
        metadata=ckpt_meta,
    )
    return cfg.preset


def resolve_model_cfg_from_ckpt(
    ckpt_path: str | Path,
    requested: str = "auto",
    *,
    is_priv_qcritic: bool = False,
    wire_version: int | None = None,
) -> V72ModelConfig:
    """Infer full V72ModelConfig (preset + 7.4/no-event-gru flags) from safetensors header+metadata."""
    resolved_arch = resolve_arch_from_ckpt(ckpt_path, requested)
    if resolved_arch == "tiny":
        wv = WIRE_VERSION_V72 if wire_version is None else int(wire_version)
        return V72ModelConfig.from_preset("tiny", is_priv_qcritic=is_priv_qcritic, wire_version=wv)
    with st_safe_open(str(ckpt_path), framework="numpy") as f:
        ckpt_keys = list(f.keys())
        ckpt_shapes = {k: tuple(int(d) for d in f.get_slice(k).get_shape()) for k in ckpt_keys}
        ckpt_meta = dict(f.metadata() or {})
    return infer_model_cfg_from_ckpt(
        ckpt_keys,
        ckpt_shapes,
        preset=resolved_arch,
        is_priv_qcritic=is_priv_qcritic,
        wire_version=wire_version,
        metadata=ckpt_meta,
    )


def _import_mahcu_tpu_ext() -> Any:
    try:
        import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Compiled `_mahcu_tpu_ext` is required for live rollouts (`pixi run test-tpu-host`)."
        ) from exc
    return mext


def _make_rollout_packer(cfg: V72ModelConfig, kernel_ops: dict[str, Any]) -> Any | None:
    mega = kernel_ops.get("rollout_mega_6l")
    can_pack = (
        mega is not None
        and hasattr(mega, "pack_weights")
        and supports_vertical_vmem_backbone(cfg)
        and cfg.enable_graph_bias
    )
    if not can_pack:
        return None
    return jax.jit(lambda p: mega.pack_weights(p, cfg))


def _pack_model_for_rollout(
    params: ParamsDict,
    pack_fn: Any | None,
    sharding: jax.sharding.SingleDeviceSharding,
) -> ParamsDict:
    p_dev: ParamsDict = jax.device_put(params, sharding)
    if pack_fn is None:
        return p_dev
    packed = jax.device_put(pack_fn(p_dev), sharding)
    return {**p_dev, "_stacked_rollout_w": packed}


def _call_flat_part4_slices(
    mext: Any,
    b_h: int,
    b_o0: int,
    b_o1: int,
    b_o2: int,
    wire_version: int = WIRE_VERSION_V72,
) -> dict[str, Any]:
    if int(wire_version) >= WIRE_VERSION_V73:
        return mext.flat_part4_slices(b_h, b_o0, b_o1, b_o2, wire_version=int(wire_version))
    return mext.flat_part4_slices(b_h, b_o0, b_o1, b_o2)


def _make_tpu_pool(
    mext: Any,
    tables_dir: str,
    *,
    batch_per_cohort: int,
    num_cohorts: int,
    num_threads: int,
    seed: int,
    privq_factorization_a: bool = True,
    wire_version: int = WIRE_VERSION_V72,
) -> Any:
    kwargs: dict[str, Any] = {
        "batch_per_cohort": int(batch_per_cohort),
        "num_cohorts": int(num_cohorts),
        "num_threads": int(num_threads),
        "seed": int(seed),
        "privq_factorization_a": bool(privq_factorization_a),
    }
    if int(wire_version) >= WIRE_VERSION_V73:
        kwargs["wire_version"] = int(wire_version)
    return mext.MahCuTpuPool(str(tables_dir), **kwargs)


def _flat_slice_start(slices: dict[str, Any], key: str) -> int:
    v = slices[key]
    return int(v[0]) if isinstance(v, (tuple, list)) else int(v)


def _unpack_flat_part4(
    flat_u32: jax.Array,
    bs: tuple[int, int, int, int],
    slices: dict[str, Any],
    wire_version: int = WIRE_VERSION_V72,
) -> tuple[
    tuple[
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array | None,
        jax.Array | None,
    ],
    ...,
]:
    prefixes = ("h", "o0", "o1", "o2")
    is_v73 = int(wire_version) >= WIRE_VERSION_V73
    max_ev = MAX_EVENTS_V73 if is_v73 else MAX_EVENTS_V72
    s_meta = _flat_slice_start(slices, "meta")
    meta = lax.bitcast_convert_type(flat_u32[s_meta : s_meta + 2 * sum(bs)], jnp.int32)
    out: list[
        tuple[
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array | None,
            jax.Array | None,
        ]
    ] = []
    moff = 0
    for b_k, pfx in zip(bs, prefixes):
        s_t = _flat_slice_start(slices, f"{pfx}_tok")
        tok_k = lax.bitcast_convert_type(
            flat_u32[s_t : s_t + (b_k * SEQ_LEN * 128) // 2], jnp.uint16
        ).reshape(b_k, SEQ_LEN, 128)
        s_e = _flat_slice_start(slices, f"{pfx}_ev")
        ev_k = flat_u32[s_e : s_e + b_k * max_ev].reshape(b_k, max_ev)
        s_d = _flat_slice_start(slices, f"{pfx}_desc")
        desc_k = lax.bitcast_convert_type(
            flat_u32[s_d : s_d + (b_k * 32 * 16) // 4], jnp.int8
        ).reshape(b_k, 32, 16)
        tok_ext_k: jax.Array | None = None
        cand_feat_k: jax.Array | None = None
        if is_v73:
            s_ext = _flat_slice_start(slices, f"{pfx}_tok_ext")
            tok_ext_k = lax.bitcast_convert_type(
                flat_u32[s_ext : s_ext + (b_k * SEQ_LEN * TOK_EXT_COLS_V73) // 2],
                jnp.uint16,
            ).reshape(b_k, SEQ_LEN, TOK_EXT_COLS_V73)
            s_cf = _flat_slice_start(slices, f"{pfx}_cand_feat")
            cand_feat_k = lax.bitcast_convert_type(
                flat_u32[s_cf : s_cf + (b_k * 32 * CAND_FEAT_COLS_V73) // 2],
                jnp.uint16,
            ).reshape(b_k, 32, CAND_FEAT_COLS_V73)
        el_k = meta[moff : moff + b_k]
        lc_k = meta[moff + b_k : moff + 2 * b_k]
        moff += 2 * b_k
        out.append((tok_k, ev_k, el_k, desc_k, lc_k, tok_ext_k, cand_feat_k))
    return tuple(out)


def _select_actions(
    logits: jax.Array,
    legal_counts: jax.Array,
    rng_key: jax.Array,
    *,
    temp_explore: float,
    temp_explore_frac: float,
    explore: bool,
) -> tuple[jax.Array, jax.Array]:
    lc_safe = jnp.maximum(legal_counts.astype(jnp.int32), jnp.int32(1))
    valid = jnp.arange(32, dtype=jnp.int32)[None, :] < lc_safe[:, None]
    lg = logits.astype(jnp.float32)
    ch_greedy = jnp.argmax(jnp.where(valid, lg, jnp.float32(-1.0e30)), axis=-1).astype(jnp.int32)
    if (not explore) or temp_explore_frac <= 0.0 or temp_explore <= 0.0:
        return ch_greedy, rng_key
    next_key, k_act, k_ber = jax.random.split(rng_key, 3)
    ch_exp, _, _, _ = sample_gumbel_actions_dense_bk(
        k_act, lg, None, lc_safe, temperature=float(temp_explore)
    )
    do_exp = (legal_counts.astype(jnp.int32) >= jnp.int32(2)) & jax.random.bernoulli(
        k_ber, p=float(temp_explore_frac), shape=lc_safe.shape
    )
    return jnp.where(do_exp, ch_exp, ch_greedy), next_key


class _DiverseTableRunner:
    """Frozen Hero + rotating N-opponent table runner (supports 0, 1, 2, 3, or 4+ opp ckpts)."""

    def __init__(
        self,
        *,
        mext: Any,
        actor_cfg: V72ModelConfig,
        hero_params_dev: ParamsDict,
        opp_cfgs: list[V72ModelConfig],
        opp_inf_list: list[Any],
        rollout_ops: dict[str, Any],
        opp_ops_by_dir: dict[bool, dict[str, Any]] | None = None,
        batch_per_cohort: int,
        mixed_table_frac: float,
        temp_explore: float,
        temp_explore_frac: float,
        sharding: jax.sharding.SingleDeviceSharding,
        is_cpu: bool,
    ) -> None:
        self.mext = mext
        self.actor_cfg = actor_cfg
        self.wire_version = int(actor_cfg.wire_version)
        self.hero_params = hero_params_dev
        self.opp_cfgs = opp_cfgs
        self.opp_inf_list = opp_inf_list
        self.has_opps = bool(opp_inf_list)
        self.bc = int(batch_per_cohort)
        self.sharding = sharding
        self.is_cpu = bool(is_cpu)
        self.hero_seat_mixed = np.arange(self.bc, dtype=np.int32) & 3
        n_mirror = round(self.bc * max(0.0, min(1.0, 1.0 - float(mixed_table_frac))))
        self.is_mixed_lane = np.arange(self.bc, dtype=np.int32) >= n_mirror
        self._triples_jit_cache: dict[
            tuple[V72ModelConfig, V72ModelConfig, V72ModelConfig], Any
        ] = {}
        self._opp_full_jit_cache: dict[V72ModelConfig, Any] = {}
        self.rollout_ops = rollout_ops
        self.opp_ops_by_dir: dict[bool, dict[str, Any]] = (
            dict(opp_ops_by_dir)
            if opp_ops_by_dir is not None
            else {bool(actor_cfg.directed_graph_bias): rollout_ops}
        )
        self.temp_explore = float(temp_explore)
        self.temp_explore_frac = float(temp_explore_frac)

        if self.has_opps:
            self.b_h = min(self.bc, max(64, ((int(self.bc * 0.75) + 63) // 64) * 64))
            self.b_o = min(self.bc, max(64, ((int(self.bc * 0.35) + 63) // 64) * 64))
            if self.bc < 64:
                self.b_h = self.bc
                self.b_o = self.bc
            self.fp4_slices = _call_flat_part4_slices(
                mext, self.b_h, self.b_o, self.b_o, self.b_o, self.wire_version
            )
            self.bs4 = (self.b_h, self.b_o, self.b_o, self.b_o)

        @functools.partial(jax.jit, static_argnames=("explore",))
        def _selfplay_jit(
            h_params: ParamsDict,
            tok_u16: jax.Array,
            ev_u32: jax.Array,
            el_i32: jax.Array,
            desc_bk: jax.Array,
            lc_i32: jax.Array,
            rng_key: jax.Array,
            tok_ext_u16: jax.Array | None = None,
            cand_feat_u16: jax.Array | None = None,
            *,
            explore: bool,
        ) -> tuple[jax.Array, jax.Array]:
            lc_safe = jnp.maximum(lc_i32, jnp.int32(1))
            out = forward_model(
                h_params,
                actor_cfg,
                lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
                tokens_ext_bf16=_as_bf16_opt(tok_ext_u16),
                events_u32=ev_u32,
                event_lens=el_i32,
                desc_bk=desc_bk,
                cand_feat_bf16=_as_bf16_opt(cand_feat_u16),
                legal_counts=lc_safe,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rollout_ops,
            )
            assert out.action_logits is not None
            return _select_actions(
                out.action_logits,
                lc_i32,
                rng_key,
                temp_explore=self.temp_explore,
                temp_explore_frac=self.temp_explore_frac,
                explore=explore,
            )

        self._selfplay_jit = _selfplay_jit

    def _get_mixed_jit(self, o_cfgs: tuple[V72ModelConfig, V72ModelConfig, V72ModelConfig]) -> Any:
        key = (o_cfgs[0], o_cfgs[1], o_cfgs[2])
        fn = self._triples_jit_cache.get(key)
        if fn is not None:
            return fn
        actor_cfg = self.actor_cfg
        wire_version = self.wire_version
        rollout_ops = self.rollout_ops
        o_ops_triple = tuple(
            self.opp_ops_by_dir.get(bool(oc.directed_graph_bias), rollout_ops) for oc in o_cfgs
        )
        bs4 = self.bs4
        fp4_slices = self.fp4_slices
        t_exp = self.temp_explore
        t_frac = self.temp_explore_frac

        @functools.partial(jax.jit, static_argnames=("explore",))
        def _mixed_flat4_jit(
            h_params: ParamsDict,
            o0_inf: Any,
            o1_inf: Any,
            o2_inf: Any,
            flat_u32: jax.Array,
            rng_key: jax.Array,
            *,
            explore: bool,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            b0, b1, b2, b3 = _unpack_flat_part4(
                flat_u32, bs4, fp4_slices, wire_version=wire_version
            )
            tok_h, ev_h, el_h, desc_h, lc_h, tok_ext_h, cand_feat_h = b0
            lc_h_safe = jnp.maximum(lc_h, jnp.int32(1))
            out_h = forward_model(
                h_params,
                actor_cfg,
                lax.bitcast_convert_type(tok_h, jnp.bfloat16),
                tokens_ext_bf16=_as_bf16_opt(tok_ext_h),
                events_u32=ev_h,
                event_lens=el_h,
                desc_bk=desc_h,
                cand_feat_bf16=_as_bf16_opt(cand_feat_h),
                legal_counts=lc_h_safe,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rollout_ops,
            )
            assert out_h.action_logits is not None
            ch_h, next_key = _select_actions(
                out_h.action_logits,
                lc_h,
                rng_key,
                temp_explore=t_exp,
                temp_explore_frac=t_frac,
                explore=explore,
            )
            opp_chs: list[jax.Array] = []
            for o_inf, o_cfg, o_ops, bk in zip(
                (o0_inf, o1_inf, o2_inf), o_cfgs, o_ops_triple, (b1, b2, b3)
            ):
                tok_o, ev_o, el_o, desc_o, lc_o, tok_ext_o, cand_feat_o = bk
                o_is_v73 = int(o_cfg.wire_version) >= WIRE_VERSION_V73
                lc_o_safe = jnp.maximum(lc_o, jnp.int32(1))
                out_o = forward_model(
                    eval_infer_params_to_dict(o_inf),
                    o_cfg,
                    lax.bitcast_convert_type(tok_o, jnp.bfloat16),
                    tokens_ext_bf16=(_as_bf16_opt(tok_ext_o) if o_is_v73 else None),
                    events_u32=ev_o,
                    event_lens=el_o,
                    desc_bk=desc_o,
                    cand_feat_bf16=(_as_bf16_opt(cand_feat_o) if o_is_v73 else None),
                    legal_counts=lc_o_safe,
                    return_dense_bk=True,
                    skip_value_head=True,
                    skip_belief_heads=True,
                    kernel_ops=o_ops,
                )
                assert out_o.action_logits is not None
                valid_o = jnp.arange(32, dtype=jnp.int32)[None, :] < lc_o_safe[:, None]
                ch_o = jnp.argmax(
                    jnp.where(
                        valid_o, out_o.action_logits.astype(jnp.float32), jnp.float32(-1.0e30)
                    ),
                    axis=-1,
                ).astype(jnp.int32)
                opp_chs.append(ch_o)
            return ch_h, opp_chs[0], opp_chs[1], opp_chs[2], next_key

        self._triples_jit_cache[key] = _mixed_flat4_jit
        return _mixed_flat4_jit

    def _get_opp_full_jit(self, o_cfg: V72ModelConfig) -> Any:
        key = o_cfg
        fn = self._opp_full_jit_cache.get(key)
        if fn is not None:
            return fn
        o_ops = self.opp_ops_by_dir.get(bool(o_cfg.directed_graph_bias), self.rollout_ops)

        @jax.jit
        def _opp_full_jit(
            o_inf: Any,
            tok_u16: jax.Array,
            ev_u32: jax.Array,
            el_i32: jax.Array,
            desc_bk: jax.Array,
            lc_i32: jax.Array,
            tok_ext_u16: jax.Array | None = None,
            cand_feat_u16: jax.Array | None = None,
        ) -> jax.Array:
            lc_s = jnp.maximum(lc_i32, jnp.int32(1))
            out_o = forward_model(
                eval_infer_params_to_dict(o_inf),
                o_cfg,
                lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
                tokens_ext_bf16=_as_bf16_opt(tok_ext_u16),
                events_u32=ev_u32,
                event_lens=el_i32,
                desc_bk=desc_bk,
                cand_feat_bf16=_as_bf16_opt(cand_feat_u16),
                legal_counts=lc_s,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=o_ops,
            )
            assert out_o.action_logits is not None
            valid_o = jnp.arange(32, dtype=jnp.int32)[None, :] < lc_s[:, None]
            return jnp.argmax(
                jnp.where(valid_o, out_o.action_logits.astype(jnp.float32), jnp.float32(-1.0e30)),
                axis=-1,
            ).astype(jnp.int32)

        self._opp_full_jit_cache[key] = _opp_full_jit
        return _opp_full_jit

    def step_actions(
        self,
        pool: Any,
        cohort: int,
        view: dict[str, Any],
        rng_key: jax.Array,
        *,
        explore: bool,
        opp_rotation: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, jax.Array]:
        """Run Hero (+ optional rotating diverse opponents) -> `(chosen_local, hero_gids, key)`."""
        is_v73 = self.wire_version >= WIRE_VERSION_V73
        if not self.has_opps:
            raw: tuple[Any, ...] = (
                view["tok_pub_pad128_u16"],
                view["events_u32"],
                view["event_lens"],
                view["desc_bk"],
                view["legal_counts"],
            )
            if is_v73:
                raw = (*raw, view["tok_ext_u16"], view["cand_feat_u16"])
            if self.is_cpu:
                raw = tuple(np.array(x, copy=True) for x in raw)
            dev_arrs = jax.device_put(raw, self.sharding)
            if is_v73:
                tok_d, ev_d, el_d, db_d, lc_d, tok_ext_d, cf_d = dev_arrs
            else:
                tok_d, ev_d, el_d, db_d, lc_d = dev_arrs
                tok_ext_d = None
                cf_d = None
            ch_d, rng_key = self._selfplay_jit(
                self.hero_params,
                tok_d,
                ev_d,
                el_d,
                db_d,
                lc_d,
                rng_key,
                tok_ext_d,
                cf_d,
                explore=explore,
            )
            ch_h = np.asarray(jax.device_get(ch_d), dtype=np.int32)
            return ch_h, np.arange(self.bc, dtype=np.int32), rng_key

        n_o = len(self.opp_inf_list)
        i0 = (opp_rotation + 0) % n_o
        i1 = (opp_rotation + 1) % n_o
        i2 = (opp_rotation + 2) % n_o
        o_cfgs = (self.opp_cfgs[i0], self.opp_cfgs[i1], self.opp_cfgs[i2])
        o_infs = (self.opp_inf_list[i0], self.opp_inf_list[i1], self.opp_inf_list[i2])

        actor_seat = np.asarray(view["actor_seat"], dtype=np.int32)
        rel = (actor_seat - self.hero_seat_mixed) & 3
        bucket_id = np.where(self.is_mixed_lane, rel, 0).astype(np.uint8)
        flat_u32, counts4, overflow, gids0, gids1, gids2, gids3 = (
            pool.pack_rollout_step_flat_3opp_u32(
                cohort, bucket_id, self.b_h, self.b_o, self.b_o, self.b_o
            )
        )
        if not bool(overflow):
            flat_arr = np.array(flat_u32, copy=True) if self.is_cpu else flat_u32
            flat_d = jax.device_put(flat_arr, self.sharding)
            mixed_fn = self._get_mixed_jit(o_cfgs)
            ch_h_d, ch_o0_d, ch_o1_d, ch_o2_d, rng_key = mixed_fn(
                self.hero_params, o_infs[0], o_infs[1], o_infs[2], flat_d, rng_key, explore=explore
            )
            ch_h, ch_o0, ch_o1, ch_o2 = jax.device_get((ch_h_d, ch_o0_d, ch_o1_d, ch_o2_d))
            c0, c1, c2, c3 = (int(counts4[0]), int(counts4[1]), int(counts4[2]), int(counts4[3]))
            chosen_local = np.zeros((self.bc,), dtype=np.int32)
            g0 = np.asarray(gids0[:c0], dtype=np.int32)
            if c0 > 0:
                chosen_local[g0] = np.asarray(ch_h[:c0], dtype=np.int32)
            if c1 > 0:
                chosen_local[np.asarray(gids1[:c1], dtype=np.int32)] = np.asarray(
                    ch_o0[:c1], dtype=np.int32
                )
            if c2 > 0:
                chosen_local[np.asarray(gids2[:c2], dtype=np.int32)] = np.asarray(
                    ch_o1[:c2], dtype=np.int32
                )
            if c3 > 0:
                chosen_local[np.asarray(gids3[:c3], dtype=np.int32)] = np.asarray(
                    ch_o2[:c3], dtype=np.int32
                )
            return chosen_local, g0, rng_key

        raw_ov: tuple[Any, ...] = (
            view["tok_pub_pad128_u16"],
            view["events_u32"],
            view["event_lens"],
            view["desc_bk"],
            view["legal_counts"],
        )
        if is_v73:
            raw_ov = (*raw_ov, view["tok_ext_u16"], view["cand_feat_u16"])
        if self.is_cpu:
            raw_ov = tuple(np.array(x, copy=True) for x in raw_ov)
        dev_ov = jax.device_put(raw_ov, self.sharding)
        if is_v73:
            tok_d, ev_d, el_d, db_d, lc_d, tok_ext_d, cf_d = dev_ov
        else:
            tok_d, ev_d, el_d, db_d, lc_d = dev_ov
            tok_ext_d = None
            cf_d = None
        ch_h_d, rng_key = self._selfplay_jit(
            self.hero_params,
            tok_d,
            ev_d,
            el_d,
            db_d,
            lc_d,
            rng_key,
            tok_ext_d,
            cf_d,
            explore=explore,
        )
        ch_full = np.array(jax.device_get(ch_h_d), dtype=np.int32, copy=True)
        for o_idx in range(3):
            mask_o = bucket_id == (o_idx + 1)
            if bool(np.any(mask_o)):
                opp_fn = self._get_opp_full_jit(o_cfgs[o_idx])
                o_is_v73 = int(o_cfgs[o_idx].wire_version) >= WIRE_VERSION_V73
                ch_o_all = np.asarray(
                    jax.device_get(
                        opp_fn(
                            o_infs[o_idx],
                            tok_d,
                            ev_d,
                            el_d,
                            db_d,
                            lc_d,
                            tok_ext_d if o_is_v73 else None,
                            cf_d if o_is_v73 else None,
                        )
                    ),
                    dtype=np.int32,
                )
                ch_full[mask_o] = ch_o_all[mask_o]
        hero_gids = np.flatnonzero(bucket_id == 0).astype(np.int32)
        return ch_full, hero_gids, rng_key


class _PendingHeroState:
    __slots__ = (
        "actor_seat",
        "event_lens",
        "events_u32",
        "scores_at_t",
        "tok_ext_u16",
        "tok_pub_u16",
    )

    def __init__(
        self,
        *,
        actor_seat: int,
        tok_pub_u16: np.ndarray,
        events_u32: np.ndarray,
        event_lens: int,
        scores_at_t: np.ndarray,
        tok_ext_u16: np.ndarray | None = None,
    ) -> None:
        self.actor_seat = int(actor_seat)
        self.tok_pub_u16 = tok_pub_u16
        self.events_u32 = events_u32
        self.event_lens = int(event_lens)
        self.scores_at_t = scores_at_t
        self.tok_ext_u16 = tok_ext_u16


class VPubRingBuffer:
    """Compact host ring buffer for Hero-turn public states + exact terminal ranks & scores."""

    def __init__(self, capacity: int, wire_version: int = WIRE_VERSION_V72) -> None:
        cap = max(1, int(capacity))
        self.capacity = cap
        self.wire_version = int(wire_version)
        self.max_events = (
            MAX_EVENTS_V73 if self.wire_version >= WIRE_VERSION_V73 else MAX_EVENTS_V72
        )
        self.size = 0
        self.write_ptr = 0
        self.tok_pub_u16 = np.empty((cap, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16)
        self.tok_ext_u16: np.ndarray | None = (
            np.empty((cap, SEQ_LEN, TOK_EXT_COLS_V73), dtype=np.uint16)
            if self.wire_version >= WIRE_VERSION_V73
            else None
        )
        self.events_u32 = np.empty((cap, self.max_events), dtype=np.uint32)
        self.event_lens = np.empty((cap,), dtype=np.int32)
        self.rel_ranks = np.empty((cap, 4), dtype=np.int8)
        self.rel_scores = np.empty((cap, 4), dtype=np.float32)

    def append_hanchan(
        self,
        records: list[_PendingHeroState],
        term_rank4_abs: np.ndarray,
        final_scores_pts_abs: np.ndarray,
    ) -> int:
        if not records:
            return 0
        trk = np.asarray(term_rank4_abs, dtype=np.int8)
        fsc = np.asarray(final_scores_pts_abs, dtype=np.float32)
        if np.any(trk < 0) or np.any(trk > 3):
            return 0
        for rec in records:
            idx = self.write_ptr
            s = rec.actor_seat & 3
            self.tok_pub_u16[idx] = rec.tok_pub_u16
            if self.tok_ext_u16 is not None:
                if rec.tok_ext_u16 is None:
                    raise ValueError(
                        "VPubRingBuffer(wire_version>=7) requires non-None rec.tok_ext_u16"
                    )
                self.tok_ext_u16[idx] = rec.tok_ext_u16
            self.events_u32[idx] = rec.events_u32
            self.event_lens[idx] = rec.event_lens
            for r in range(4):
                abs_p = (s + r) & 3
                self.rel_ranks[idx, r] = trk[abs_p]
                self.rel_scores[idx, r] = float(fsc[abs_p] - rec.scores_at_t[abs_p])
            self.write_ptr = (idx + 1) % self.capacity
            if self.size < self.capacity:
                self.size += 1
        return len(records)

    def sample_batch(self, rng: np.random.Generator, mb_size: int) -> dict[str, np.ndarray]:
        if self.size <= 0:
            raise RuntimeError("VPubRingBuffer is empty")
        idx = rng.integers(0, self.size, size=int(mb_size))
        batch: dict[str, np.ndarray] = {
            "tok_pub_u16": np.ascontiguousarray(self.tok_pub_u16[idx]),
            "events_u32": np.ascontiguousarray(self.events_u32[idx]),
            "event_lens": np.ascontiguousarray(self.event_lens[idx]),
            "rel_ranks": np.ascontiguousarray(self.rel_ranks[idx]),
            "rel_scores": np.ascontiguousarray(self.rel_scores[idx]),
        }
        if self.tok_ext_u16 is not None:
            batch["tok_ext_u16"] = np.ascontiguousarray(self.tok_ext_u16[idx])
        return batch


@dataclass
class VPubValDataset:
    """Held-out full-hanchan validation split for `V_pub` evaluation."""

    tok_pub_u16: np.ndarray
    events_u32: np.ndarray
    event_lens: np.ndarray
    rel_ranks: np.ndarray
    rel_scores: np.ndarray
    sample_desc_bk: np.ndarray
    sample_legal_counts: np.ndarray
    num_hanchans: int
    tok_ext_u16: np.ndarray | None = None
    sample_cand_feat_u16: np.ndarray | None = None


def _pad_chunk_np(arr: np.ndarray, target_b: int) -> np.ndarray:
    n = int(arr.shape[0])
    if n == target_b:
        return np.ascontiguousarray(arr)
    pad = np.repeat(arr[:1], target_b - n, axis=0)
    return np.ascontiguousarray(np.concatenate([arr, pad], axis=0))


def collect_vpub_val_dataset(
    *,
    mext: Any,
    tables_dir: str,
    runner: _DiverseTableRunner,
    val_games: int,
    max_val_states: int,
    batch_per_cohort: int,
    num_threads: int,
    val_seed: int,
    min_legal_count: int,
    rng_key: jax.Array,
    wire_version: int = WIRE_VERSION_V72,
) -> tuple[VPubValDataset, jax.Array]:
    """Collect held-out full-hanchan validation states (strictly disjoint from training & eval)."""
    t0 = time.perf_counter()
    bc = int(batch_per_cohort)
    is_v73 = int(wire_version) >= WIRE_VERSION_V73
    val_pool = _make_tpu_pool(
        mext,
        str(tables_dir),
        batch_per_cohort=bc,
        num_cohorts=1,
        num_threads=int(num_threads),
        seed=int(val_seed),
        privq_factorization_a=True,
        wire_version=int(wire_version),
    )
    val_pool.reset_cohort(0, True, True)
    per_lane: list[list[_PendingHeroState]] = [[] for _ in range(bc)]
    val_seat_per_lane = np.arange(bc, dtype=np.int32) & 3
    ar_bc = np.arange(bc, dtype=np.int32)

    completed: list[tuple[list[_PendingHeroState], np.ndarray, np.ndarray]] = []
    target_games = max(1, int(val_games))
    sample_desc_bk: np.ndarray | None = None
    sample_lc: np.ndarray | None = None
    sample_cand_feat_u16: np.ndarray | None = None
    tick = 0

    while len(completed) < target_games:
        view = val_pool.views(0)
        pre_scores_pts = np.asarray(view["scores4"], dtype=np.float32) * np.float32(SCORE_UNIT_PTS)
        chosen_local, hero_gids, rng_key = runner.step_actions(
            val_pool, 0, view, rng_key, explore=False, opp_rotation=(tick // 64)
        )
        lc_all = np.asarray(view["legal_counts"], dtype=np.int32)
        seat_all = np.asarray(view["actor_seat"], dtype=np.int32)
        if hero_gids.size > 0:
            keep = (lc_all[hero_gids] >= int(min_legal_count)) & (
                seat_all[hero_gids] == val_seat_per_lane[hero_gids]
            )
            if bool(np.any(keep)):
                sel_gids = hero_gids[np.flatnonzero(keep)]
                tok_sub = np.array(view["tok_pub_pad128_u16"][sel_gids], dtype=np.uint16, copy=True)
                tok_ext_sub = (
                    np.array(view["tok_ext_u16"][sel_gids], dtype=np.uint16, copy=True)
                    if is_v73
                    else None
                )
                ev_sub = np.array(view["events_u32"][sel_gids], dtype=np.uint32, copy=True)
                el_sub = np.array(view["event_lens"][sel_gids], dtype=np.int32, copy=True)
                if sample_desc_bk is None and sel_gids.size >= 1:
                    k_take = min(8, int(sel_gids.size))
                    sample_desc_bk = np.array(
                        view["desc_bk"][sel_gids[:k_take]], dtype=np.int8, copy=True
                    )
                    sample_lc = np.array(lc_all[sel_gids[:k_take]], dtype=np.int32, copy=True)
                    if is_v73:
                        sample_cand_feat_u16 = np.array(
                            view["cand_feat_u16"][sel_gids[:k_take]], dtype=np.uint16, copy=True
                        )
                for j, g in enumerate(sel_gids.tolist()):
                    per_lane[g].append(
                        _PendingHeroState(
                            actor_seat=int(seat_all[g]) & 3,
                            tok_pub_u16=tok_sub[j],
                            events_u32=ev_sub[j],
                            event_lens=int(el_sub[j]),
                            scores_at_t=pre_scores_pts[g].copy(),
                            tok_ext_u16=(tok_ext_sub[j] if tok_ext_sub is not None else None),
                        )
                    )

        acts = np.ascontiguousarray(view["cand_action_id_bk"][ar_bc, chosen_local], dtype=np.int32)
        val_pool.step_and_encode(0, acts, encode_priv=False, auto_reset=True, skip_compact=True)
        v_post = val_pool.views(0)
        td_b = np.asarray(v_post["term_done"], dtype=np.uint8) != 0
        if bool(np.any(td_b)):
            post_scores_pts = pre_scores_pts + np.asarray(
                v_post["ds4_pts"], dtype=np.float32
            ) * np.float32(SCORE_UNIT_PTS)
            trk_all = np.asarray(v_post["term_rank4"], dtype=np.int8)
            for g_i in np.flatnonzero(td_b).tolist():
                recs_g = per_lane[g_i]
                per_lane[g_i] = []
                if recs_g and np.all((trk_all[g_i] >= 0) & (trk_all[g_i] < 4)):
                    completed.append((recs_g, trk_all[g_i].copy(), post_scores_pts[g_i].copy()))
                    if len(completed) >= target_games:
                        break
        tick += 1

    flat: list[tuple[_PendingHeroState, np.ndarray, np.ndarray]] = []
    for recs_h, trk_h, fsc_h in completed[:target_games]:
        for rec in recs_h:
            flat.append((rec, trk_h, fsc_h))

    val_rng = np.random.default_rng(int(val_seed) ^ 0x56505542)
    if max_val_states > 0 and len(flat) > int(max_val_states):
        idx = val_rng.choice(len(flat), size=int(max_val_states), replace=False)
        idx.sort()
        flat = [flat[int(i)] for i in idx.tolist()]

    n_val = len(flat)
    tok_pub = np.stack([r.tok_pub_u16 for r, _, _ in flat], axis=0)
    tok_ext: np.ndarray | None = None
    if is_v73:
        tok_ext = np.stack(
            [
                r.tok_ext_u16
                if r.tok_ext_u16 is not None
                else np.zeros((SEQ_LEN, TOK_EXT_COLS_V73), dtype=np.uint16)
                for r, _, _ in flat
            ],
            axis=0,
        )
    events = np.stack([r.events_u32 for r, _, _ in flat], axis=0)
    ev_lens = np.array([r.event_lens for r, _, _ in flat], dtype=np.int32)
    rel_ranks = np.zeros((n_val, 4), dtype=np.int8)
    rel_scores = np.zeros((n_val, 4), dtype=np.float32)
    for i, (r, trk, fsc) in enumerate(flat):
        s = r.actor_seat & 3
        for rel in range(4):
            ap = (s + rel) & 3
            rel_ranks[i, rel] = trk[ap]
            rel_scores[i, rel] = float(fsc[ap] - r.scores_at_t[ap])

    if sample_desc_bk is None or sample_lc is None:
        sample_desc_bk = np.full((1, 32, 16), -1, dtype=np.int8)
        sample_desc_bk[0, 0, 0] = 0
        sample_desc_bk[0, 0, 1] = 1
        sample_desc_bk[0, 0, 3] = 0
        sample_desc_bk[0, 0, 7] = 0
        sample_lc = np.array([1], dtype=np.int32)
        if is_v73:
            sample_cand_feat_u16 = np.zeros((1, 32, CAND_FEAT_COLS_V73), dtype=np.uint16)

    dt = time.perf_counter() - t0
    print(
        f"[train_vpub] held-out val ready: games={target_games} states={n_val:,} ({dt:.1f}s)",
        flush=True,
    )
    return (
        VPubValDataset(
            tok_pub_u16=tok_pub,
            events_u32=events,
            event_lens=ev_lens,
            rel_ranks=rel_ranks,
            rel_scores=rel_scores,
            sample_desc_bk=sample_desc_bk,
            sample_legal_counts=sample_lc,
            num_hanchans=target_games,
            tok_ext_u16=tok_ext,
            sample_cand_feat_u16=sample_cand_feat_u16,
        ),
        rng_key,
    )


def evaluate_vpub_val(
    critic_params: ParamsDict,
    frozen_actor_params: ParamsDict,
    actor_cfg: V72ModelConfig,
    val_data: VPubValDataset,
    u4_np: np.ndarray,
    *,
    eval_jit: Any,
    eval_mb: int,
    sharding: jax.sharding.SingleDeviceSharding,
) -> dict[str, float]:
    """Compute exact held-out `val_rank4_ce`, `val_hlgauss_ce`, `val_util_mse`, `val_util_r2`."""
    n_val = int(val_data.tok_pub_u16.shape[0])
    mb = max(1, int(eval_mb))
    rk4_all = np.zeros((n_val, 4, 4), dtype=np.float32)
    hlg_ce_sum = 0.0
    has_tok_ext = val_data.tok_ext_u16 is not None
    for off in range(0, n_val, mb):
        end = min(n_val, off + mb)
        n_c = end - off
        if has_tok_ext:
            assert val_data.tok_ext_u16 is not None
            tok_d, ev_d, el_d, sc_d, tok_ext_d = jax.device_put(
                (
                    _pad_chunk_np(val_data.tok_pub_u16[off:end], mb),
                    _pad_chunk_np(val_data.events_u32[off:end], mb),
                    _pad_chunk_np(val_data.event_lens[off:end], mb),
                    _pad_chunk_np(val_data.rel_scores[off:end], mb),
                    _pad_chunk_np(val_data.tok_ext_u16[off:end], mb),
                ),
                sharding,
            )
            r4_d, hlg_d = eval_jit(
                critic_params, frozen_actor_params, tok_d, ev_d, el_d, sc_d, tok_ext_d
            )
        else:
            tok_d, ev_d, el_d, sc_d = jax.device_put(
                (
                    _pad_chunk_np(val_data.tok_pub_u16[off:end], mb),
                    _pad_chunk_np(val_data.events_u32[off:end], mb),
                    _pad_chunk_np(val_data.event_lens[off:end], mb),
                    _pad_chunk_np(val_data.rel_scores[off:end], mb),
                ),
                sharding,
            )
            r4_d, hlg_d = eval_jit(critic_params, frozen_actor_params, tok_d, ev_d, el_d, sc_d)
        r4_h, hlg_h = jax.device_get((r4_d, hlg_d))
        rk4_all[off:end] = np.asarray(r4_h[:n_c], dtype=np.float32)
        hlg_ce_sum += float(np.sum(np.asarray(hlg_h[:n_c], dtype=np.float64)))

    lg = rk4_all.astype(np.float64)
    mx = np.max(lg, axis=-1, keepdims=True)
    logp = lg - (mx + np.log(np.sum(np.exp(lg - mx), axis=-1, keepdims=True)))
    tgt = np.clip(val_data.rel_ranks.astype(np.int64), 0, 3)

    flat_lp = logp.reshape(-1, 4)
    flat_t = tgt.reshape(-1)
    val_rank4_ce = float(-np.mean(flat_lp[np.arange(flat_t.size), flat_t]))
    val_hero_rank4_ce = float(-np.mean(logp[:, 0, :][np.arange(n_val), tgt[:, 0]]))
    val_hlgauss_ce = float(hlg_ce_sum / max(1, n_val))

    p_hero = np.exp(logp[:, 0, :])
    v_pred = np.sum(p_hero * u4_np.astype(np.float64)[None, :], axis=-1)
    v_true = u4_np.astype(np.float64)[tgt[:, 0]]
    err = v_pred - v_true
    val_util_mse = float(np.mean(err * err))
    var_y = float(np.var(v_true))
    val_util_r2 = float(1.0 - val_util_mse / max(var_y, 1.0e-12))
    val_util_bias = float(np.mean(err))

    return {
        "val_rank4_ce": val_rank4_ce,
        "val_hero_rank4_ce": val_hero_rank4_ce,
        "val_hlgauss_ce": val_hlgauss_ce,
        "val_util_mse": val_util_mse,
        "val_util_r2": val_util_r2,
        "val_util_bias": val_util_bias,
    }


def _init_clearml_task(args: argparse.Namespace, meta_cfg: dict[str, Any]) -> Any | None:
    if not bool(args.clearml_log):
        return None
    if "CLEARML_CONFIG_FILE" not in os.environ:
        default_conf = Path.home() / "tmp" / "clearml-server" / "client.conf"
        if default_conf.exists():
            os.environ["CLEARML_CONFIG_FILE"] = str(default_conf)
    try:
        from clearml import Task
    except ImportError:
        print("[train_vpub] WARN: clearml not installed; skipping --clearml-log", file=sys.stderr)
        return None
    tags = [t.strip() for t in str(args.clearml_tags).split(",") if t.strip()]
    task_name = str(args.clearml_name).strip() or f"v722_vpub_{meta_cfg['arch']}_s{args.seed}"
    try:
        task = Task.init(
            project_name=str(args.clearml_project),
            task_name=task_name,
            tags=tags,
            reuse_last_task_id=False,
            auto_connect_frameworks=False,
            auto_resource_monitoring=False,
        )
        task.set_comment(
            f"Path C4 Frozen-Backbone Actor V_pub trainer (11 critic.* tensors, "
            f"{meta_cfg['critic_params']:,} trainable params, git_sha={meta_cfg['git_sha']}). "
            f"Parent actor={args.actor_ckpt}, opp_ckpts={args.opp_ckpts or 'selfplay_only'}. "
            "Gate: max|Delta policy_logit| == 0.0 and monotone val_rank4_ce / val_util_r2 gain."
        )
        task.connect(meta_cfg, name="RunConfig")
        task.set_user_properties(
            git_sha=str(meta_cfg["git_sha"]),
            arch=str(meta_cfg["arch"]),
            wire_version=str(meta_cfg["wire_version"]),
            max_events=str(meta_cfg["max_events"]),
            critic_params=str(meta_cfg["critic_params"]),
            parent_actor=Path(str(args.actor_ckpt)).name,
            seed=str(args.seed),
            val_seed=str(args.val_seed),
        )
        return task
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"[train_vpub] WARN: ClearML init failed: {exc}", file=sys.stderr)
        return None


def _log_clearml_scalars(task: Any | None, step: int, row: dict[str, Any]) -> None:
    if task is None:
        return
    try:
        logger = task.get_logger()
        logger.report_scalar("VPub/Loss_Rank4_CE", "train", float(row["rank4_ce"]), step)
        logger.report_scalar("VPub/Loss_HLGauss_CE", "train", float(row["hlgauss_ce"]), step)
        logger.report_scalar("VPub/Train_Util_MSE", "train", float(row["util_mse"]), step)
        logger.report_scalar("VPub/LR", "lr", float(row["lr"]), step)
        logger.report_scalar("VPub/Grad_Norm", "grad_norm", float(row["grad_norm"]), step)
        if "decisions_per_sec" in row:
            logger.report_scalar(
                "VPub/Throughput_DecPerSec", "dec_s", float(row["decisions_per_sec"]), step
            )
        if "val_rank4_ce" in row:
            logger.report_scalar("VPub/Loss_Rank4_CE", "val", float(row["val_rank4_ce"]), step)
            logger.report_scalar(
                "VPub/Val_Hero_Rank4_CE", "val", float(row["val_hero_rank4_ce"]), step
            )
            logger.report_scalar("VPub/Loss_HLGauss_CE", "val", float(row["val_hlgauss_ce"]), step)
            logger.report_scalar("VPub/Val_Util_MSE", "val", float(row["val_util_mse"]), step)
            logger.report_scalar("VPub/Val_Util_R2", "val", float(row["val_util_r2"]), step)
            logger.report_scalar("VPub/Val_Util_Bias", "val", float(row["val_util_bias"]), step)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"[train_vpub] WARN: ClearML scalar log failed: {exc}", file=sys.stderr)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _append_jsonl(path: Path, record: dict[str, Any], *, fsync: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
        f.flush()
        if fsync:
            os.fsync(f.fileno())


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Path C4 Frozen-Backbone Actor V_pub Trainer (trains ONLY the 11 critic.* tensors)."
        )
    )
    ap.add_argument("--actor-ckpt", required=True, help="Frozen Hero actor.eval_ema.safetensors.")
    ap.add_argument(
        "--opp-ckpts",
        default="",
        help=(
            "Optional comma-separated list of diverse opponent checkpoints "
            "(e.g. S2B_v2,Kagashi_v2,Dama-Sniper_v2,Ananta_v2)."
        ),
    )
    ap.add_argument("--tables-dir", "--tables", dest="tables_dir", default="mahcu/assets")
    ap.add_argument("--out-ckpt", required=True, help="Output actor_vpub.safetensors path.")
    ap.add_argument(
        "--out-dir", default="", help="Optional logs/metrics dir (default: out-ckpt parent)."
    )
    ap.add_argument(
        "--arch",
        default="auto",
        choices=(
            "21m",
            "14m",
            "14m_rec",
            "18m",
            "27m",
            "54m",
            "fast12m",
            "5m",
            "5m_clean",
            "5m_rec",
            "5m_loop222",
            "w384_loop220",
            "5m_d8",
            "6m",
            "4m",
            "4m_nogru",
            "auto",
        ),
    )
    ap.add_argument(
        "--wire-version",
        type=int,
        default=WIRE_VERSION_V72,
        choices=(WIRE_VERSION_V72, WIRE_VERSION_V73),
        help="MahCu wire version: 6 (Hydra 7.2 default) or 7 (Hydra 7.3).",
    )
    ap.add_argument("--gens", type=int, default=120)
    ap.add_argument("--batch-per-cohort", type=int, default=512)
    ap.add_argument("--num-cohorts", type=int, default=2)
    ap.add_argument("--num-threads", type=int, default=0)
    ap.add_argument("--mb-size", type=int, default=2048)
    ap.add_argument("--decisions-per-gen", type=int, default=65536)
    ap.add_argument("--updates-per-gen", type=int, default=16)
    ap.add_argument("--ring-capacity", type=int, default=262144)
    ap.add_argument("--mixed-table-frac", type=float, default=0.75)
    ap.add_argument("--min-legal-count", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--min-lr", type=float, default=3.0e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup-gens", type=int, default=8)
    ap.add_argument("--hlgauss-weight", type=float, default=0.25)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--ema-beta", type=float, default=0.98)
    ap.add_argument("--temp-explore", type=float, default=0.15)
    ap.add_argument("--temp-explore-frac", type=float, default=0.05)
    ap.add_argument("--reinit-critic", action="store_true", help="Re-init critic.* from scratch.")
    ap.add_argument("--seed", type=int, default=410000)
    ap.add_argument("--val-seed", type=int, default=420000)
    ap.add_argument("--val-games", type=int, default=128)
    ap.add_argument("--max-val-states", type=int, default=16384)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument(
        "--use-tier2-pallas",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use Tier-2 Pallas Mosaic kernels for frozen Actor encode (True on TPU, False on CPU).",
    )
    ap.add_argument("--clearml-log", action="store_true")
    ap.add_argument("--clearml-project", default="Hydra3/v7.2")
    ap.add_argument("--clearml-name", default="")
    ap.add_argument("--clearml-tags", default="v7.2.2,tpu,vpub,path_c4,frozen_backbone")
    return ap


def run_vpub_training(args: argparse.Namespace) -> dict[str, Any]:
    """Execute end-to-end frozen-backbone Actor `V_pub` training, validation, and verification."""
    if int(args.seed) in FORBIDDEN_EVAL_SEEDS or int(args.val_seed) in FORBIDDEN_EVAL_SEEDS:
        raise ValueError(
            f"Seeds 81000/91000 are reserved for canonical eval; got seed={args.seed}, "
            f"val_seed={args.val_seed}"
        )
    if int(args.seed) == int(args.val_seed):
        raise ValueError(f"Training seed and validation seed must differ (both {args.seed})")

    mext = _import_mahcu_tpu_ext()
    out_ckpt = Path(args.out_ckpt)
    out_dir = Path(args.out_dir) if str(args.out_dir).strip() else out_ckpt.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "vpub_metrics.jsonl"

    dev = jax.devices()[0]
    sharding = jax.sharding.SingleDeviceSharding(dev)
    is_cpu = dev.platform != "tpu"
    use_tier2 = (not is_cpu) if args.use_tier2_pallas is None else bool(args.use_tier2_pallas)
    if is_cpu:
        use_tier2 = False
    tpu_info = detect_tpu_kernel_config("tier2" if use_tier2 else "xla")
    wire_version = int(getattr(args, "wire_version", WIRE_VERSION_V72))
    is_v73 = wire_version >= WIRE_VERSION_V73
    actor_cfg = resolve_model_cfg_from_ckpt(
        args.actor_ckpt, args.arch, is_priv_qcritic=False, wire_version=wire_version
    )
    actor_arch = actor_cfg.preset
    _, rollout_ops = make_kernel_ops(
        tpu_info.backend, directed_graph_bias=actor_cfg.directed_graph_bias
    )
    opp_ops_by_dir: dict[bool, dict[str, Any]] = {bool(actor_cfg.directed_graph_bias): rollout_ops}
    parent_meta = load_safetensors_metadata(args.actor_ckpt)
    base_actor_host = load_safetensors_params(args.actor_ckpt, actor_cfg)

    actor_packer = _make_rollout_packer(actor_cfg, rollout_ops)
    frozen_actor_dev = _pack_model_for_rollout(base_actor_host, actor_packer, sharding)

    if bool(args.reinit_critic):
        fresh = init_model_params(actor_cfg, seed=int(args.seed) ^ 0xC4C40001)
        init_critic = extract_critic_params(fresh)
    else:
        init_critic = project_critic_simbav2(
            extract_critic_params(base_actor_host), rms_eps=actor_cfg.rms_eps
        )
    critic_params = {
        k: jax.device_put(jnp.array(v, copy=True), sharding) for k, v in init_critic.items()
    }
    ema_critic = {
        k: jax.device_put(jnp.array(v, copy=True), sharding) for k, v in init_critic.items()
    }
    opt_init = init_vpub_opt_state(init_critic)
    opt_state = VPubOptState(
        step=jax.device_put(jnp.array(opt_init.step, copy=True), sharding),
        adam_m={
            k: jax.device_put(jnp.array(v, copy=True), sharding) for k, v in opt_init.adam_m.items()
        },
        adam_v={
            k: jax.device_put(jnp.array(v, copy=True), sharding) for k, v in opt_init.adam_v.items()
        },
    )

    opp_paths = [p.strip() for p in str(args.opp_ckpts or "").split(",") if p.strip()]
    opp_cfgs: list[V72ModelConfig] = []
    opp_inf_list: list[Any] = []
    for op_path in opp_paths:
        o_cfg = resolve_model_cfg_from_ckpt(
            op_path, "auto", is_priv_qcritic=False, wire_version=wire_version
        )
        o_dir = bool(o_cfg.directed_graph_bias)
        if o_dir not in opp_ops_by_dir:
            _, opp_ops_by_dir[o_dir] = make_kernel_ops(tpu_info.backend, directed_graph_bias=o_dir)
        o_ops = opp_ops_by_dir[o_dir]
        o_p = load_safetensors_params(op_path, o_cfg)
        o_pack = _make_rollout_packer(o_cfg, o_ops)
        o_dev = _pack_model_for_rollout(o_p, o_pack, sharding)
        opp_cfgs.append(o_cfg)
        opp_inf_list.append(jax.device_put(pack_eval_infer_params(o_dev, o_cfg), sharding))

    u4_np = np.ascontiguousarray(payoff_vector("arena"), dtype=np.float32)
    u4_d = jax.device_put(jnp.asarray(u4_np, dtype=jnp.float32), sharding)
    git_sha = get_git_sha()
    critic_param_cnt = count_params(critic_params)

    meta_cfg = {
        **dict(vars(args)),
        "arch": actor_arch,
        "wire_version": int(actor_cfg.wire_version),
        "max_events": int(actor_cfg.max_events),
        "critic_params": critic_param_cnt,
        "total_actor_params": count_params(base_actor_host),
        "backend": tpu_info.backend,
        "chip_name": tpu_info.chip_name,
        "git_sha": git_sha,
        "opp_count": len(opp_paths),
    }
    cml_task = _init_clearml_task(args, meta_cfg)

    bc = int(args.batch_per_cohort)
    num_cohorts = max(1, int(args.num_cohorts))
    mb_size = int(args.mb_size)
    runner = _DiverseTableRunner(
        mext=mext,
        actor_cfg=actor_cfg,
        hero_params_dev=frozen_actor_dev,
        opp_cfgs=opp_cfgs,
        opp_inf_list=opp_inf_list,
        rollout_ops=rollout_ops,
        opp_ops_by_dir=opp_ops_by_dir,
        batch_per_cohort=bc,
        mixed_table_frac=float(args.mixed_table_frac) if opp_paths else 0.0,
        temp_explore=float(args.temp_explore),
        temp_explore_frac=float(args.temp_explore_frac),
        sharding=sharding,
        is_cpu=is_cpu,
    )

    print(
        f"[train_vpub] arch={actor_arch} wire_v={actor_cfg.wire_version} "
        f"max_ev={actor_cfg.max_events} critic_params={critic_param_cnt:,} "
        f"backend={tpu_info.backend} device={tpu_info.chip_name} opps={len(opp_paths)} "
        f"gens={args.gens} mb={mb_size} lr={args.lr:.2e} wd={args.wd:.3f} "
        f"seed={args.seed} val_seed={args.val_seed}",
        flush=True,
    )

    rng_key = jax.device_put(jax.random.PRNGKey(int(args.seed) ^ 0x56500001), sharding)
    np_rng = np.random.default_rng(int(args.seed))

    val_data, rng_key = collect_vpub_val_dataset(
        mext=mext,
        tables_dir=str(args.tables_dir),
        runner=runner,
        val_games=int(args.val_games),
        max_val_states=int(args.max_val_states),
        batch_per_cohort=bc,
        num_threads=int(args.num_threads),
        val_seed=int(args.val_seed),
        min_legal_count=int(args.min_legal_count),
        rng_key=rng_key,
        wire_version=wire_version,
    )

    @jax.jit
    def _eval_batch_jit(
        cp: ParamsDict,
        f_actor: ParamsDict,
        tok_u16: jax.Array,
        ev_u32: jax.Array,
        el_i32: jax.Array,
        rel_sc: jax.Array,
        tok_ext_u16: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        enc, orig_b = vpub_encode_frozen(
            f_actor,
            actor_cfg,
            tok_u16,
            ev_u32,
            el_i32,
            tok_ext_u16=tok_ext_u16,
            kernel_ops=rollout_ops,
        )
        rk4, hlg = vpub_value_head_forward(cp, actor_cfg, enc, orig_b)
        p_tgt = vpub_hlgauss_target_probs(
            rel_sc[:, 0].astype(jnp.float32),
            n_bins=int(hlg.shape[-1]),
            v_min=VPUB_HL_GAUSS_MIN,
            v_max=VPUB_HL_GAUSS_MAX,
            sigma=VPUB_HL_GAUSS_SIGMA,
        )
        hlg_per_row = -jnp.sum(
            p_tgt * jax.nn.log_softmax(hlg.astype(jnp.float32), axis=-1), axis=-1
        )
        return rk4.astype(jnp.float32), hlg_per_row.astype(jnp.float32)

    donate_kw: dict[str, Any] = {"donate_argnums": (0, 1)} if (not is_cpu) else {}

    @functools.partial(jax.jit, **donate_kw)
    def _train_step_jit(
        cp: ParamsDict,
        opt: VPubOptState,
        f_actor: ParamsDict,
        batch: dict[str, jax.Array],
        lr_j: jax.Array,
    ) -> tuple[ParamsDict, VPubOptState, dict[str, jax.Array]]:
        enc, orig_b = vpub_encode_frozen(
            f_actor,
            actor_cfg,
            batch["tok_pub_u16"],
            batch["events_u32"],
            batch["event_lens"],
            tok_ext_u16=batch.get("tok_ext_u16"),
            kernel_ops=rollout_ops,
        )
        return vpub_critic_step_from_encoded(
            cp,
            opt,
            actor_cfg,
            enc,
            orig_b,
            batch["rel_ranks"],
            batch["rel_scores"],
            u4_d,
            lr=lr_j,
            wd=float(args.wd),
            hlgauss_weight=float(args.hlgauss_weight),
            max_grad_norm=float(args.max_grad_norm),
        )

    @jax.jit
    def _ema_step_jit(e_cp: ParamsDict, cp: ParamsDict) -> ParamsDict:
        blended = update_ema(e_cp, cp, float(args.ema_beta))
        return project_critic_simbav2(blended, rms_eps=actor_cfg.rms_eps)

    val_before = evaluate_vpub_val(
        ema_critic,
        frozen_actor_dev,
        actor_cfg,
        val_data,
        u4_np,
        eval_jit=_eval_batch_jit,
        eval_mb=mb_size,
        sharding=sharding,
    )
    print(
        f"[train_vpub] BEFORE: val_rank4_ce={val_before['val_rank4_ce']:.5f} "
        f"val_hero_ce={val_before['val_hero_rank4_ce']:.5f} "
        f"val_hlg_ce={val_before['val_hlgauss_ce']:.5f} "
        f"val_util_mse={val_before['val_util_mse']:.5f} "
        f"val_util_r2={val_before['val_util_r2']:+.4f}",
        flush=True,
    )

    train_pool = _make_tpu_pool(
        mext,
        str(args.tables_dir),
        batch_per_cohort=bc,
        num_cohorts=num_cohorts,
        num_threads=int(args.num_threads),
        seed=int(args.seed),
        privq_factorization_a=True,
        wire_version=wire_version,
    )
    for c in range(num_cohorts):
        train_pool.reset_cohort(c, True, True)

    per_cohort_lane: list[list[list[_PendingHeroState]]] = [
        [[] for _ in range(bc)] for _ in range(num_cohorts)
    ]
    ring = VPubRingBuffer(int(args.ring_capacity), wire_version=wire_version)
    ar_bc = np.arange(bc, dtype=np.int32)
    train_seat_per_lane = runner.hero_seat_mixed

    preempt = {"requested": False}

    def _handle_sig(_signum: int, _frame: Any) -> None:
        preempt["requested"] = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    tick_seq = 0
    cohort_cursor = 0
    total_decisions = 0
    total_hanchans = 0
    gens_completed = 0
    ticks_per_gen = max(1, (int(args.decisions_per_gen) + bc - 1) // bc)
    updates_per_gen = max(1, int(args.updates_per_gen))
    total_updates = max(1, int(args.gens) * updates_per_gen)
    warmup_updates = max(0, int(args.warmup_gens) * updates_per_gen)
    min_ring_fill = min(int(args.ring_capacity), max(mb_size * 4, int(args.decisions_per_gen) // 2))

    # Strictly synchronized MahCuTpuPool stepping (never overlap pool calls across threads).
    def _run_sync_tick() -> int:
        nonlocal tick_seq, cohort_cursor, rng_key, total_hanchans
        c = cohort_cursor
        cohort_cursor = (cohort_cursor + 1) % num_cohorts
        view = train_pool.views(c)
        pre_scores_pts = np.asarray(view["scores4"], dtype=np.float32) * np.float32(SCORE_UNIT_PTS)
        chosen_local, hero_gids, rng_key = runner.step_actions(
            train_pool, c, view, rng_key, explore=True, opp_rotation=(tick_seq // 64) + c
        )
        lc_all = np.asarray(view["legal_counts"], dtype=np.int32)
        seat_all = np.asarray(view["actor_seat"], dtype=np.int32)
        if hero_gids.size > 0:
            # Filter mirror lanes to 1 deterministic seat per lane (`g & 3`, matching
            # `runner.hero_seat_mixed` and `collect_vpub_val_dataset`) so mirror and mixed
            # lanes record at exact 1:1 parity instead of a 4:1 mirror-vs-mixed train skew.
            keep = (lc_all[hero_gids] >= int(args.min_legal_count)) & (
                seat_all[hero_gids] == train_seat_per_lane[hero_gids]
            )
            if bool(np.any(keep)):
                sel_gids = hero_gids[np.flatnonzero(keep)]
                tok_sub = np.array(view["tok_pub_pad128_u16"][sel_gids], dtype=np.uint16, copy=True)
                tok_ext_sub = (
                    np.array(view["tok_ext_u16"][sel_gids], dtype=np.uint16, copy=True)
                    if is_v73
                    else None
                )
                ev_sub = np.array(view["events_u32"][sel_gids], dtype=np.uint32, copy=True)
                el_sub = np.array(view["event_lens"][sel_gids], dtype=np.int32, copy=True)
                for j, g in enumerate(sel_gids.tolist()):
                    per_cohort_lane[c][g].append(
                        _PendingHeroState(
                            actor_seat=int(seat_all[g]) & 3,
                            tok_pub_u16=tok_sub[j],
                            events_u32=ev_sub[j],
                            event_lens=int(el_sub[j]),
                            scores_at_t=pre_scores_pts[g].copy(),
                            tok_ext_u16=(tok_ext_sub[j] if tok_ext_sub is not None else None),
                        )
                    )
        acts = np.ascontiguousarray(view["cand_action_id_bk"][ar_bc, chosen_local], dtype=np.int32)
        train_pool.step_and_encode(c, acts, encode_priv=False, auto_reset=True, skip_compact=True)
        v_post = train_pool.views(c)
        td_b = np.asarray(v_post["term_done"], dtype=np.uint8) != 0
        if bool(np.any(td_b)):
            post_scores_pts = pre_scores_pts + np.asarray(
                v_post["ds4_pts"], dtype=np.float32
            ) * np.float32(SCORE_UNIT_PTS)
            trk_all = np.asarray(v_post["term_rank4"], dtype=np.int8)
            for g_i in np.flatnonzero(td_b).tolist():
                recs_g = per_cohort_lane[c][g_i]
                per_cohort_lane[c][g_i] = []
                if recs_g:
                    added = ring.append_hanchan(recs_g, trk_all[g_i], post_scores_pts[g_i])
                    if added > 0:
                        total_hanchans += 1
        tick_seq += 1
        return bc

    t_prime = time.perf_counter()
    while ring.size < min_ring_fill and (not preempt["requested"]):
        _run_sync_tick()
    print(
        f"[train_vpub] ring primed: size={ring.size:,} hanchans={total_hanchans} "
        f"ticks={tick_seq} ({time.perf_counter() - t_prime:.1f}s)",
        flush=True,
    )

    best_val_ce = float(val_before["val_rank4_ce"])
    best_critic_host = params_to_numpy_f32(ema_critic)
    best_val_metrics = dict(val_before)
    best_gen = 0
    global_step = 0
    t_train_start = time.perf_counter()

    for gen in range(1, int(args.gens) + 1):
        if preempt["requested"]:
            break
        t_gen = time.perf_counter()
        gen_decisions = 0
        for _ in range(ticks_per_gen):
            gen_decisions += _run_sync_tick()
            total_decisions += bc

        aux_acc = {
            "loss_total": 0.0,
            "rank4_ce": 0.0,
            "hero_rank4_ce": 0.0,
            "hlgauss_ce": 0.0,
            "util_mse": 0.0,
            "util_bias": 0.0,
            "grad_norm": 0.0,
        }
        nf_cnt = 0
        lr_val = float(args.lr)
        for _ in range(updates_per_gen):
            global_step += 1
            lr_val = cosine_lr(
                global_step,
                total_steps=total_updates,
                warmup_steps=warmup_updates,
                peak_lr=float(args.lr),
                min_lr=float(args.min_lr),
            )
            mb_np = ring.sample_batch(np_rng, mb_size)
            mb_d = jax.device_put(mb_np, sharding)
            lr_d = jax.device_put(jnp.float32(lr_val), sharding)
            critic_params, opt_state, aux_d = _train_step_jit(
                critic_params, opt_state, frozen_actor_dev, mb_d, lr_d
            )
            aux_h = {k: float(v) for k, v in jax.device_get(aux_d).items()}
            if aux_h["nonfinite"] > 0.5:
                nf_cnt += 1
            else:
                ema_critic = _ema_step_jit(ema_critic, critic_params)
            for k in aux_acc:
                aux_acc[k] += aux_h[k]

        inv_u = 1.0 / float(max(1, updates_per_gen))
        for k in aux_acc:
            aux_acc[k] *= inv_u

        gen_wall = max(time.perf_counter() - t_gen, 1.0e-6)
        elapsed = max(time.perf_counter() - t_train_start, 1.0e-6)
        dec_per_sec = float(gen_decisions) / gen_wall
        gens_completed = gen

        row: dict[str, Any] = {
            "gen": gen,
            "step": global_step,
            "decisions": total_decisions,
            "decisions_per_sec": dec_per_sec,
            "lr": lr_val,
            **aux_acc,
            "nonfinite": nf_cnt,
            "ring_size": ring.size,
            "hanchans_completed": total_hanchans,
            "gen_wall_s": gen_wall,
            "elapsed_s": elapsed,
        }

        do_val = (int(args.eval_every) > 0 and gen % int(args.eval_every) == 0) or gen in (
            1,
            int(args.gens),
        )
        if do_val:
            val_m = evaluate_vpub_val(
                ema_critic,
                frozen_actor_dev,
                actor_cfg,
                val_data,
                u4_np,
                eval_jit=_eval_batch_jit,
                eval_mb=mb_size,
                sharding=sharding,
            )
            row.update(val_m)
            if val_m["val_rank4_ce"] < best_val_ce:
                best_val_ce = val_m["val_rank4_ce"]
                best_critic_host = params_to_numpy_f32(ema_critic)
                best_val_metrics = dict(val_m)
                best_gen = gen

        _append_jsonl(metrics_path, row, fsync=(gen == int(args.gens)))
        _log_clearml_scalars(cml_task, gen, row)

        if gen in (1, int(args.gens)) or gen % 10 == 0 or do_val:
            val_str = (
                f" | val_rk4={row['val_rank4_ce']:.5f} val_mse={row['val_util_mse']:.5f} "
                f"val_r2={row['val_util_r2']:+.4f}"
                if "val_rank4_ce" in row
                else ""
            )
            print(
                f"[train_vpub] gen={gen:3d}/{args.gens} dec={total_decisions:,} "
                f"dec/s={dec_per_sec:,.0f} lr={lr_val:.2e} rk4={aux_acc['rank4_ce']:.5f} "
                f"hlg={aux_acc['hlgauss_ce']:.5f} mse={aux_acc['util_mse']:.5f} "
                f"gn={aux_acc['grad_norm']:.3f} nf={nf_cnt}{val_str}",
                flush=True,
            )

    # Final validation on latest EMA if preempted before final eval.
    val_after = evaluate_vpub_val(
        ema_critic,
        frozen_actor_dev,
        actor_cfg,
        val_data,
        u4_np,
        eval_jit=_eval_batch_jit,
        eval_mb=mb_size,
        sharding=sharding,
    )
    if val_after["val_rank4_ce"] <= best_val_ce:
        best_critic_host = params_to_numpy_f32(ema_critic)
        best_val_metrics = dict(val_after)
        best_gen = gens_completed

    selected_critic_jax = {
        k: jnp.asarray(np.ascontiguousarray(v, dtype=np.float32), dtype=jnp.float32)
        for k, v in best_critic_host.items()
    }
    merged_actor = merge_critic_params(base_actor_host, selected_critic_jax)

    # Mandatory bit-exact frozen-backbone policy identity verification before saving!
    max_policy_diff = verify_policy_bit_identical(
        base_actor_host,
        merged_actor,
        actor_cfg,
        sample_tok_u16=val_data.tok_pub_u16,
        sample_events_u32=val_data.events_u32,
        sample_event_lens=val_data.event_lens,
        sample_desc_bk=val_data.sample_desc_bk,
        sample_legal_counts=val_data.sample_legal_counts,
        sample_tok_ext_u16=val_data.tok_ext_u16,
        sample_cand_feat_u16=val_data.sample_cand_feat_u16,
    )
    print(
        f"[train_vpub] policy integrity verified: max|Delta policy_logit|={max_policy_diff:.1f} "
        f"(best_gen={best_gen}, val_rank4_ce={best_val_metrics['val_rank4_ce']:.5f}, "
        f"val_util_mse={best_val_metrics['val_util_mse']:.5f}, "
        f"val_util_r2={best_val_metrics['val_util_r2']:+.4f})",
        flush=True,
    )

    out_meta = dict(parent_meta)
    out_meta.update(
        {
            "vpub_trained": "true",
            "vpub_version": "v7.2.2_c4",
            "vpub_parent_actor": str(args.actor_ckpt),
            "vpub_opp_ckpts": str(args.opp_ckpts or ""),
            "vpub_critic_params": str(critic_param_cnt),
            "vpub_best_gen": str(best_gen),
            "vpub_gens_completed": str(gens_completed),
            "vpub_val_rank4_ce": f"{best_val_metrics['val_rank4_ce']:.6f}",
            "vpub_val_hero_rank4_ce": f"{best_val_metrics['val_hero_rank4_ce']:.6f}",
            "vpub_val_hlgauss_ce": f"{best_val_metrics['val_hlgauss_ce']:.6f}",
            "vpub_val_util_mse": f"{best_val_metrics['val_util_mse']:.6f}",
            "vpub_val_util_r2": f"{best_val_metrics['val_util_r2']:.6f}",
            "vpub_val_util_bias": f"{best_val_metrics['val_util_bias']:.6f}",
            "vpub_policy_max_diff": f"{max_policy_diff:.1f}",
            "vpub_seed": str(args.seed),
            "vpub_val_seed": str(args.val_seed),
            "git_sha": git_sha,
        }
    )
    save_safetensors_numpy(
        out_ckpt,
        params_to_numpy_f32(merged_actor),
        metadata=out_meta,
        cfg=actor_cfg,
    )

    summary = {
        "out_ckpt": str(out_ckpt),
        "arch": actor_arch,
        "wire_version": int(actor_cfg.wire_version),
        "max_events": int(actor_cfg.max_events),
        "critic_params": critic_param_cnt,
        "best_gen": best_gen,
        "gens_completed": gens_completed,
        "total_decisions": total_decisions,
        "total_hanchans": total_hanchans,
        "max_policy_logit_diff": max_policy_diff,
        "val_before": val_before,
        "val_best": best_val_metrics,
        "val_final": val_after,
        "git_sha": git_sha,
        "config": dict(vars(args)),
    }
    summary_path = out_dir / "vpub_summary.json"
    _write_json_atomic(summary_path, summary)

    if cml_task is not None:
        try:
            cml_task.upload_artifact("vpub_summary", str(summary_path))
            cml_task.close()
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"[train_vpub] WARN: ClearML close failed: {exc}", file=sys.stderr)

    print(f"[train_vpub] saved actor_vpub checkpoint -> {out_ckpt}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    out_ckpt = Path(args.out_ckpt)
    out_dir = Path(args.out_dir) if str(args.out_dir).strip() else out_ckpt.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    exit_code = 1
    try:
        run_vpub_training(args)
        exit_code = 0
    finally:
        (out_dir / "train.exitcode").write_text(f"{exit_code}\n", encoding="utf-8")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
