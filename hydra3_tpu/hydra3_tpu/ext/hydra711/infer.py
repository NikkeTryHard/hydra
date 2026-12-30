"""Hydra 7.1.1 batch forward dispatch and jit builder."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.ext.hydra711.backbone import (
    _hydra711_encoder_xla,
    _is_tpu_target,
    _linear,
    _rmsnorm,
)
from hydra3_tpu.ext.hydra711.scorer import (
    _score_candidates_direct,
    _score_candidates_factored,
)
from hydra3_tpu.ext.hydra711.weights import (
    V71_LOGIT_SOFTCAP,
    V71_MAX_LEGAL_CANDS,
    V71_RMS_EPS,
    V71_TILE_FACES,
    Hydra711Params,
    _normalize_precision,
)
from hydra3_tpu.ext.hydra711_rollout_vmem import (
    V711_DEPTH,
    V711_FF,
    V711_HEADS,
    V711_SEQ_LEN,
    V711_WIDTH,
    Hydra711ScorerVmemWeights,
    Hydra711VmemWeights,
    hydra711_edit_scorer_vmem_pallas,
    hydra711_rollout_pallas,
    hydra711_rollout_pallas_tiled,
    hydra711_stem_pack_3g_pallas,
)


def hydra711_forward_batch(
    params: Hydra711Params,
    tokens: jax.Array,
    cands: jax.Array | None,
    n_legal: jax.Array | None,
    *,
    precision: str = "bf16",
    logit_softcap: float = V71_LOGIT_SOFTCAP,
    rms_eps: float = V71_RMS_EPS,
    factored_scorer: bool = True,
    use_pallas: bool = True,
    vmem_weights: Hydra711VmemWeights | None = None,
    scorer_weights: Hydra711ScorerVmemWeights | None = None,
    packed_vmem_weights: Hydra711VmemWeights | None = None,
    packed_scorer_weights: Hydra711ScorerVmemWeights | None = None,
    cand_words_u32: jax.Array | None = None,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Run Hydra 7.1.1 policy forward on a static batch `[B, 39, 64]` + `[B, 40, 16]`.

    Args:
        params: Stacked `Hydra711Params` loaded via `load_hydra711_params`.
        tokens: `[B, 39, 64]` tokens (`float32`, `bfloat16`, or raw BF16 `uint16` bit patterns).
        cands: `[B, K, 16]` compact legal action descriptors (`float32`, `int8`, or `int32`), or
            `None` when `cand_words_u32` is supplied on the Pallas VMEM path.
        n_legal: `[B]` legal candidate counts (`int32` / `uint8`), or `None` when encoded in
            bit 0 of `cand_words_u32[0]`.
        precision: `"bf16"` (default, native TPU MXU), `"tf32"` (`HIGH`), or `"fp32"` (`HIGHEST`).
        logit_softcap: Gemma-2 logit softcap (default `18.0`).
        rms_eps: RMSNorm epsilon (default `1e-6`).
        factored_scorer: Use zero-gather dense MXU Edit Scorer (True) or direct gather (False).
        use_pallas: Dispatch 8L BF16 encoder to vertically fused VMEM Pallas on TPU when eligible.
        vmem_weights: Optional pre-packed `Hydra711VmemWeights` (alias for `packed_vmem_weights`).
        scorer_weights: Optional pre-packed `Hydra711ScorerVmemWeights`.
        packed_vmem_weights: Optional pre-packed `Hydra711VmemWeights` (overrides `vmem_weights`).
        packed_scorer_weights: Optional pre-packed `Hydra711ScorerVmemWeights`.
        cand_words_u32: Optional pre-packed `[4, B, 40]` `uint32` candidate descriptor words
            bypassing XLA bit-packing on the Pallas Edit Scorer path.
        interpret: Run Pallas TPU CPU interpreter with race detection (`detect_races=True`).
        lp_scheduler: Optional Mosaic LP LLO scheduler flag override.

    Returns:
        `(logits [B, K] float32 with -1e30 on illegal slots, best_idx [B] int32 greedy argmax)`.
    """
    prec = _normalize_precision(precision)
    if not math.isfinite(logit_softcap) or logit_softcap < 0.0:
        raise ValueError(f"Hydra 7.1.1 logit_softcap must be finite and >= 0, got {logit_softcap}")
    if not math.isfinite(rms_eps) or rms_eps <= 0.0:
        raise ValueError(f"Hydra 7.1.1 rms_eps must be finite and > 0, got {rms_eps}")
    if tokens.dtype == jnp.uint16:
        tokens_wire = lax.bitcast_convert_type(tokens, jnp.bfloat16)
        tokens_stem = tokens_wire if prec == "bf16" else tokens_wire.astype(jnp.float32)
        tokens_f32 = tokens_wire[:, :V71_TILE_FACES, :2].astype(jnp.float32)
    else:
        tokens_stem = tokens.astype(jnp.bfloat16) if prec == "bf16" else tokens.astype(jnp.float32)
        tokens_f32 = tokens[:, :V71_TILE_FACES, :2].astype(jnp.float32)

    B, T, _ = tokens_stem.shape
    if cand_words_u32 is not None:
        K = int(cand_words_u32.shape[2])
    elif cands is not None:
        K = int(cands.shape[1])
    else:
        raise ValueError("hydra711_forward_batch requires either `cands` or `cand_words_u32`")

    D = int(params.blk_qgkv_w.shape[0])
    H = int(params.blk_q_norm.shape[1])
    HD = int(params.blk_q_norm.shape[2])
    W = H * HD
    F = int(params.blk_ff0_w.shape[1])
    bank_dt = jnp.bfloat16 if prec == "bf16" else jnp.float32

    run_pallas = (
        use_pallas
        and prec == "bf16"
        and D == V711_DEPTH
        and W == V711_WIDTH
        and H == V711_HEADS
        and F == V711_FF
        and T == V711_SEQ_LEN
        and ((_is_tpu_target(tokens_stem) and B % 16 == 0) or (interpret and B >= 1))
    )

    eff_vmem_w = packed_vmem_weights if packed_vmem_weights is not None else vmem_weights
    eff_scorer_w = packed_scorer_weights if packed_scorer_weights is not None else scorer_weights

    if run_pallas and factored_scorer and K == V71_MAX_LEGAL_CANDS:
        # Zero-copy 4-kernel VMEM pipeline: Stem+3gPack -> 2x4L Backbone -> Dual-Subblock Scorer.
        w_arg = eff_vmem_w if eff_vmem_w is not None else params
        sw_arg = eff_scorer_w if eff_scorer_w is not None else params
        x_tiled, _n_sb, _eff_sb_c = hydra711_stem_pack_3g_pallas(
            tokens_stem,
            params,
            rms_eps=rms_eps,
            interpret=interpret,
            lp_scheduler=lp_scheduler,
        )
        y_tiled = hydra711_rollout_pallas_tiled(
            x_tiled,
            w_arg,
            rms_eps=rms_eps,
            interpret=interpret,
            lp_scheduler=lp_scheduler,
        )
        if cand_words_u32 is not None:
            raw_logits = hydra711_edit_scorer_vmem_pallas(
                y_tiled,
                tokens_f32,
                None,
                None,
                sw_arg,
                cand_words_u32=cand_words_u32,
                logit_softcap=logit_softcap,
                rms_eps=rms_eps,
                interpret=interpret,
                lp_scheduler=lp_scheduler,
            )
        else:
            if cands is None or n_legal is None:
                raise ValueError("Expected cands and n_legal when cand_words_u32 is None")
            cands_i32 = (
                jnp.rint(cands).astype(jnp.int32)
                if jnp.issubdtype(cands.dtype, jnp.floating)
                else cands.astype(jnp.int32)
            )
            n_legal_i32 = n_legal.astype(jnp.int32)
            raw_logits = hydra711_edit_scorer_vmem_pallas(
                y_tiled,
                tokens_f32,
                cands_i32,
                n_legal_i32,
                sw_arg,
                logit_softcap=logit_softcap,
                rms_eps=rms_eps,
                interpret=interpret,
                lp_scheduler=lp_scheduler,
            )
    else:
        if cands is None:
            raise ValueError("Non-Pallas Hydra 7.1.1 path requires raw `cands` [B, K, 16]")
        cands_i32 = (
            jnp.rint(cands).astype(jnp.int32)
            if jnp.issubdtype(cands.dtype, jnp.floating)
            else cands.astype(jnp.int32)
        )
        # 1. Stem: linear + roles + Peri-LN stem RMSNorm -> v0
        stem = (
            _linear(tokens_stem, params.feat_w, params.feat_b, prec)
            + params.roles.astype(jnp.float32)[None, :, :]
        )
        v0 = _rmsnorm(stem, params.stem_norm, rms_eps).astype(bank_dt)

        # 2. 8-layer Full-AttnRes encoder + final RMSNorm
        if run_pallas:
            w_arg = eff_vmem_w if eff_vmem_w is not None else params
            enc_bf16 = hydra711_rollout_pallas(
                v0,
                w_arg,
                rms_eps=rms_eps,
                interpret=interpret,
                lp_scheduler=lp_scheduler,
            )
            enc_final = enc_bf16 if factored_scorer else enc_bf16.astype(jnp.float32)
        else:
            enc_final = _hydra711_encoder_xla(params, v0, prec=prec, rms_eps=rms_eps)

        # 3. Cleaned v7.1 Edit Scorer
        if factored_scorer:
            raw_logits = _score_candidates_factored(
                params, enc_final, tokens_f32, cands_i32, prec, logit_softcap, rms_eps
            )
        else:
            raw_logits = _score_candidates_direct(
                params, enc_final, tokens_f32, cands_i32, prec, logit_softcap, rms_eps
            )

    if n_legal is not None:
        n_legal_i32 = n_legal.astype(jnp.int32)
        valid = jnp.arange(K, dtype=jnp.int32)[None, :] < n_legal_i32[:, None]
    elif cand_words_u32 is not None:
        valid = (cand_words_u32[0] & jnp.uint32(1)) != jnp.uint32(0)
    else:
        raise ValueError("hydra711_forward_batch requires `n_legal` or `cand_words_u32`")
    logits_masked = jnp.where(valid, raw_logits, jnp.float32(-1.0e30))
    best_idx = jnp.argmax(logits_masked, axis=-1).astype(jnp.int32)
    return logits_masked, best_idx


hydra711_forward_pallas = hydra711_forward_batch


def make_hydra711_jit(
    *,
    precision: str = "bf16",
    logit_softcap: float = V71_LOGIT_SOFTCAP,
    rms_eps: float = V71_RMS_EPS,
    factored_scorer: bool = True,
    use_pallas: bool = True,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> Any:
    """Build a reusable `jax.jit`-compiled Hydra 7.1.1 forward function returning `(logits, best_idx)`."""
    prec = _normalize_precision(precision)
    if not math.isfinite(logit_softcap) or logit_softcap < 0.0:
        raise ValueError(f"Hydra 7.1.1 logit_softcap must be finite and >= 0, got {logit_softcap}")
    if not math.isfinite(rms_eps) or rms_eps <= 0.0:
        raise ValueError(f"Hydra 7.1.1 rms_eps must be finite and > 0, got {rms_eps}")

    @jax.jit
    def _fwd(
        params: Hydra711Params,
        tokens: jax.Array,
        cands: jax.Array,
        n_legal: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return hydra711_forward_batch(
            params,
            tokens,
            cands,
            n_legal,
            precision=prec,
            logit_softcap=logit_softcap,
            rms_eps=rms_eps,
            factored_scorer=factored_scorer,
            use_pallas=use_pallas,
            interpret=interpret,
            lp_scheduler=lp_scheduler,
        )

    return _fwd
