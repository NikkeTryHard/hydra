"""Bit-exact Hydra3 v7.2 RL losses, Semi-MDP GAE/Q-Boosting, and static-shape segment ops.

Matches all_actions_qpriv.cu, v72_rl_ops.cu, v72_model_bwd.cu, v72_heads.cu,
and v8_simbav2_hlgauss.cu.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ..config import (
    SEQ_LEN,
    V72ModelConfig,
)
from ..model import (
    ParamsDict,
    _apply_cand_direct_post_vmem,
    _fn_accepts_kwarg,
    _per_tile_readout_dispatch,
    edit_scorer_forward,
)
from .ppo_aux import kl_cov_selection_weights


def kl_cov_selection_mask(
    old_logp: jax.Array,
    adv: jax.Array,
    valid_mask: jax.Array,
    *,
    kl_cov_frac: float,
) -> tuple[jax.Array, jax.Array]:
    """Boolean support mask for ``kl_cov_selection_weights`` (``top_weight > 0.0``)."""
    top_weight, cov_raw = kl_cov_selection_weights(
        old_logp=old_logp,
        adv=adv,
        valid_mask=valid_mask,
        kl_cov_frac=kl_cov_frac,
    )
    return top_weight > jnp.float32(0.0), cov_raw


def compute_kl_cov_penalty(
    old_logp: jax.Array,
    adv: jax.Array,
    kl_per_token: jax.Array,
    valid_mask: jax.Array,
    *,
    kl_cov_frac: float,
    kl_cov_coef: float,
    denom: jax.Array | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Compute the KL-Cov surgical entropy-collapse KL penalty and scalar telemetry.

    Follows Cui et al. (May 2025, arXiv:2505.22617, Eq. 13-14) with per-valid-token normalization
    matching PPO token-mean aggregation:
      ``kl_cov_loss = kl_cov_coef * sum(top_weight * kl_per_token) / max(1, denom)``
    where ``top_weight`` is in ``[0.0, 1.0]`` (fractional ``frac * n_valid`` when
    ``frac * n_valid < 1.0`` to avoid small-microbatch overshoot) and ``denom`` defaults to
    ``sum(valid_mask)`` (and equals ``pg_denom`` inside ``actor_minibatch_loss``, matching
    ``l_pg`` and ``l_reg``).

    Returns ``(kl_cov_loss, metrics)`` with scalar telemetry keys:
      - ``kl_cov_loss``: detached scalar KL-Cov penalty added to the objective.
      - ``kl_cov_active_frac``: effective selected weight ``sum(top_weight) / max(1, n_valid)``.
      - ``kl_cov_pos_cov_mean``: weighted mean positive ``Cov_i`` over selected tokens.
    """
    frac = float(kl_cov_frac)
    coef = float(kl_cov_coef)
    if (not math.isfinite(frac)) or frac < 0.0 or frac > 1.0:
        raise ValueError(f"kl_cov_frac must be finite and in [0.0, 1.0], got {kl_cov_frac!r}")
    if (not math.isfinite(coef)) or coef < 0.0:
        raise ValueError(f"kl_cov_coef must be finite and >= 0.0, got {kl_cov_coef!r}")
    if (
        old_logp.shape != adv.shape
        or old_logp.shape != valid_mask.shape
        or old_logp.shape != kl_per_token.shape
    ):
        raise ValueError(
            "compute_kl_cov_penalty requires matching shapes for old_logp, adv, kl_per_token, "
            f"and valid_mask; got old_logp={old_logp.shape}, adv={adv.shape}, "
            f"kl_per_token={kl_per_token.shape}, valid_mask={valid_mask.shape}"
        )
    zero = jnp.float32(0.0)
    if frac <= 0.0 or coef <= 0.0 or int(old_logp.size) == 0:
        return zero, {
            "kl_cov_loss": zero,
            "kl_cov_active_frac": zero,
            "kl_cov_pos_cov_mean": zero,
        }

    top_weight, cov_raw = kl_cov_selection_weights(
        old_logp=old_logp,
        adv=adv,
        valid_mask=valid_mask,
        kl_cov_frac=frac,
    )
    valid_b = lax.stop_gradient(valid_mask.astype(jnp.bool_))
    n_valid_f = jnp.sum(valid_b.astype(jnp.float32))
    denom_f = (
        jnp.maximum(lax.stop_gradient(denom.astype(jnp.float32)), jnp.float32(1.0))
        if denom is not None
        else jnp.maximum(n_valid_f, jnp.float32(1.0))
    )
    kl_f = kl_per_token.astype(jnp.float32)
    sel_b = top_weight > zero
    l_kl_cov = jnp.float32(coef) * (jnp.sum(jnp.where(sel_b, top_weight * kl_f, zero)) / denom_f)

    w_sum = jnp.sum(top_weight)
    active_frac = jnp.where(
        n_valid_f > zero,
        w_sum / jnp.maximum(n_valid_f, jnp.float32(1.0)),
        zero,
    )
    pos_cov_mean = jnp.where(
        w_sum > zero,
        jnp.sum(top_weight * cov_raw) / jnp.maximum(w_sum, jnp.float32(1.0e-30)),
        zero,
    )
    return l_kl_cov, {
        "kl_cov_loss": lax.stop_gradient(l_kl_cov),
        "kl_cov_active_frac": lax.stop_gradient(active_frac),
        "kl_cov_pos_cov_mean": lax.stop_gradient(pos_cov_mean),
    }


class _TapBackboneVertProxy:
    """Zero-copy trace-time proxy capturing `tap_sb` from `backbone_vert_train.prestacked_sb`."""

    def __init__(self, orig: Any, tap_stage: int, sink: list[jax.Array]) -> None:
        self._orig = orig
        self._tap_stage = int(tap_stage)
        self._sink = sink

    def __getattr__(self, name: str) -> Any:
        return getattr(self._orig, name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._orig(*args, **kwargs)

    def prestacked_sb(
        self, sw: Any, cfg: V72ModelConfig, r0_sb: jax.Array, **kwargs: Any
    ) -> jax.Array:
        res = self._orig.prestacked_sb(sw, cfg, r0_sb, tap_stage=self._tap_stage, **kwargs)
        if isinstance(res, tuple) and len(res) == 2:
            enc_sb, tap_sb = res
            self._sink.append(tap_sb)
            return enc_sb
        return res


def _score_tapped_loop_logits(
    actor_params: ParamsDict,
    cfg: V72ModelConfig,
    tap_raw: jax.Array,
    batch_size: int,
    *,
    desc_i8: jax.Array | None,
    cand_game_id: jax.Array | None,
    desc_bk: jax.Array | None,
    cand_feat_bf16: jax.Array | None,
    cand_offsets: jax.Array | None,
    legal_counts: jax.Array,
    use_dense_bk: bool,
    kernel_ops: dict[str, Any] | None,
) -> jax.Array:
    """Score already final-normed tapped loop representation with sg(`scorer.*` / `readout.*`)."""
    ops = kernel_ops or {}
    tap_norm = tap_raw
    scorer_sg_params: ParamsDict = {
        k: (
            lax.stop_gradient(v)
            if (k.startswith(("scorer.", "readout.")) or k == "final_norm.gamma")
            else v
        )
        for k, v in actor_params.items()
        if k not in ("scorer.w_q_pub_rank4", "scorer.b_q_pub_rank4")
    }
    is_sb = int(tap_norm.shape[1]) != SEQ_LEN
    if cfg.uses_per_tile_readout:
        logits_pt = _per_tile_readout_dispatch(
            scorer_sg_params,
            cfg,
            tap_norm,
            is_sb=is_sb,
            orig_b=batch_size,
            desc_bk=desc_bk,
            desc_i8=desc_i8,
            cand_game_id=cand_game_id,
            cand_offsets=cand_offsets,
            legal_counts=legal_counts,
            return_dense_bk=use_dense_bk,
        )
        assert logits_pt is not None
        return logits_pt
    cf_bf = (
        lax.bitcast_convert_type(cand_feat_bf16, jnp.bfloat16)
        if (cand_feat_bf16 is not None and cand_feat_bf16.dtype == jnp.uint16)
        else cand_feat_bf16
    )
    has_v73_scorer = (
        ("scorer.w_hero_seat" in scorer_sg_params)
        or ("scorer.chi_geom_emb" in scorer_sg_params)
        or ("scorer.w_cand_feat" in scorer_sg_params)
    )
    all_k_fn = ops.get("edit_scorer_all_k")
    all_k_supports_v73 = (all_k_fn is not None) and _fn_accepts_kwarg(all_k_fn, "cand_feat_bf16")
    all_k_supports_q_pub = (all_k_fn is not None) and _fn_accepts_kwarg(all_k_fn, "skip_q_pub_head")
    all_k_supports_skip_center = (all_k_fn is not None) and _fn_accepts_kwarg(
        all_k_fn, "skip_score_center"
    )
    use_all_k = (all_k_fn is not None) and (
        (not (has_v73_scorer or cf_bf is not None)) or all_k_supports_v73
    )
    use_cand_direct_vmem = (
        (not cfg.is_priv_qcritic)
        and ("scorer.w_cand_direct" in scorer_sg_params)
        and (cf_bf is not None)
    )
    cfg_ak = dataclasses.replace(cfg, logit_softcap=0.0) if use_cand_direct_vmem else cfg
    used_vmem = False
    if is_sb and use_all_k and all_k_fn is not None and _fn_accepts_kwarg(all_k_fn, "enc_sb"):
        used_vmem = True
        kw_s: dict[str, Any] = {}
        if all_k_supports_v73 and cf_bf is not None:
            kw_s["cand_feat_bf16"] = cf_bf
        if all_k_supports_q_pub:
            kw_s["skip_q_pub_head"] = True
        if use_cand_direct_vmem and all_k_supports_skip_center:
            kw_s["skip_score_center"] = True
        logits_k1, _, _ = all_k_fn(
            scorer_sg_params,
            cfg_ak,
            None,
            desc_i8,
            cand_game_id,
            desc_bk=desc_bk,
            cand_offsets=cand_offsets,
            legal_counts=legal_counts,
            return_dense_bk=use_dense_bk,
            enc_sb=tap_norm,
            orig_B=batch_size,
            **kw_s,
        )
    else:
        if is_sb:
            unpack_fn = ops.get("unpack_games_3")
            n_sb = int(tap_norm.shape[0])
            if unpack_fn is not None:
                tap_b39 = unpack_fn(tap_norm, n_sb, batch_size)
            else:
                tap_b39 = tap_norm[:, : 3 * SEQ_LEN, :].reshape(
                    n_sb * 3, SEQ_LEN, tap_norm.shape[-1]
                )[:batch_size]
        else:
            tap_b39 = tap_norm
        logits_k1, _, _ = edit_scorer_forward(
            scorer_sg_params,
            cfg,
            tap_b39,
            desc_i8,
            cand_game_id,
            desc_bk=desc_bk,
            cand_feat_bf16=cf_bf,
            cand_offsets=cand_offsets,
            legal_counts=legal_counts,
            return_dense_bk=use_dense_bk,
            skip_q_pub_head=True,
            custom_gather_fn=ops.get("edit_scorer_gather"),
        )
    if used_vmem and use_cand_direct_vmem:
        assert cf_bf is not None
        logits_k1 = _apply_cand_direct_post_vmem(
            scorer_sg_params,
            cfg,
            logits_k1,
            desc_bk=desc_bk,
            desc_i8=desc_i8,
            cand_game_id=cand_game_id,
            cand_offsets=cand_offsets,
            legal_counts=legal_counts,
            cand_feat_bf16=cf_bf,
            batch_size=batch_size,
        )
    return logits_k1


def _extract_packed_col112_f32(tok_tile_u32: jax.Array) -> jax.Array:
    """Extract dense `col112` (`dama_yaku_live_frac`) `[..., 34]` f32 from `S2[104..120]`."""
    u32 = jnp.uint32
    lead = tok_tile_u32.shape[:-1]
    pairs = tok_tile_u32[..., 360:377].astype(u32)
    lo = lax.bitcast_convert_type(pairs << u32(16), jnp.float32)
    hi = lax.bitcast_convert_type(pairs & u32(0xFFFF0000), jnp.float32)
    return jnp.stack([lo, hi], axis=-1).reshape((*lead, 34))
