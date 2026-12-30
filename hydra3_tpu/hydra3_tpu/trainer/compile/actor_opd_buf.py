from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from ...model import ParamsDict
from ...optim import OptState, optimizer_step
from ...rl_loss import opd_buffer_minibatch_loss
from .compiled_fns import CompileInputs


@dataclass
class ActorOpdBufFns:
    actor_opd_buf_step: Any = None
    make_actor_opd_buf_step_phase: Any = None


def build_actor_opd_buf(
    inputs: CompileInputs, *, actor_cfg: Any, actor_opt_extra_kw: Any, kops: Any, rl_cfg: Any
) -> ActorOpdBufFns:
    actor_opd_buf_step: Any = None
    make_actor_opd_buf_step_phase: Any = None
    if inputs._has_opd_buffer:
        opd_buf_target_ratio = float(
            min(max(float(getattr(rl_cfg, "opd_buffer_grad_ratio_target", 0.35)), 0.25), 0.50)
        )
        opd_buf_lr_scale = float(max(float(getattr(rl_cfg, "opd_buffer_lr_scale", 1.0)), 0.0))

        def _make_actor_opd_buf_step_fn(
            pion_ov: bool | None = None,
            hb_ov: bool | None = None,
        ):
            @jax.jit(donate_argnums=(0, 1))
            def _actor_opd_buf_step_impl(
                actor_params: ParamsDict,
                actor_opt: OptState,
                tok_pub_u16: jax.Array,
                events_u32: jax.Array,
                event_lens: jax.Array,
                desc_bk: jax.Array,
                legal_counts: jax.Array,
                sigma_star: jax.Array,
                q_completed: jax.Array,
                old_logits: jax.Array,
                override_mask: jax.Array,
                dq_gain: jax.Array,
                gamma_purif: jax.Array,
                valid_row_mask: jax.Array,
                pg_g_norm: jax.Array,
                lr: jax.Array,
                region_a_lr_mult: jax.Array | None = None,
                reset_muon_m: jax.Array | None = None,
                tok_ext_u16: jax.Array | None = None,
                cand_feat_u16: jax.Array | None = None,
                v73_new_layer_lr_mult: jax.Array | None = None,
            ):
                """Stage-S3 dense Buffer-OPD step with global RMS scaling & KL staleness guard."""

                def _buf_loss_fn(p: ParamsDict):
                    return opd_buffer_minibatch_loss(
                        p,
                        actor_cfg,
                        rl_cfg,
                        tok_pub_u16=tok_pub_u16,
                        events_u32=events_u32,
                        event_lens=event_lens,
                        desc_bk=desc_bk,
                        legal_counts=legal_counts,
                        sigma_star=sigma_star,
                        q_completed=q_completed,
                        old_logits=old_logits,
                        override_mask=override_mask,
                        dq_gain=dq_gain,
                        gamma_purif=gamma_purif,
                        tok_ext_u16=tok_ext_u16,
                        cand_feat_u16=cand_feat_u16,
                        valid_row_mask=valid_row_mask,
                        kernel_ops=kops,
                    )

                (loss_buf, b_aux), g_raw = jax.value_and_grad(_buf_loss_fn, has_aux=True)(
                    actor_params
                )
                opd_g_sq = jnp.float32(0.0)
                for g_leaf in jax.tree.leaves(g_raw):
                    gf = g_leaf.astype(jnp.float32)
                    opd_g_sq = opd_g_sq + jnp.sum(gf * gf)
                opd_g_norm = jnp.sqrt(jnp.maximum(opd_g_sq, jnp.float32(0.0)))
                pg_gn_f = pg_g_norm.astype(jnp.float32)
                raw_ratio = jnp.where(
                    pg_gn_f > jnp.float32(1.0e-12),
                    opd_g_norm / jnp.maximum(pg_gn_f, jnp.float32(1.0e-12)),
                    jnp.float32(0.0),
                )
                eff_mult = jnp.where(
                    (opd_g_norm > jnp.float32(1.0e-12)) & (pg_gn_f > jnp.float32(1.0e-12)),
                    jnp.clip(
                        jnp.float32(opd_buf_target_ratio)
                        / jnp.maximum(raw_ratio, jnp.float32(1.0e-12)),
                        jnp.float32(1.0e-4),
                        jnp.float32(100.0),
                    ),
                    jnp.where(
                        opd_g_norm > jnp.float32(1.0e-12), jnp.float32(1.0), jnp.float32(0.0)
                    ),
                )
                eff_ratio = jnp.where(
                    pg_gn_f > jnp.float32(1.0e-12),
                    (opd_g_norm * eff_mult) / jnp.maximum(pg_gn_f, jnp.float32(1.0e-12)),
                    jnp.float32(0.0),
                )
                kl_drift = b_aux["opd_buf_kl_drift"].astype(jnp.float32)
                skip_step = (
                    (~jnp.isfinite(kl_drift))
                    | (kl_drift > jnp.float32(0.25))
                    | (~jnp.isfinite(loss_buf))
                    | (opd_g_norm <= jnp.float32(1.0e-12))
                    | (b_aux["opd_buf_active_rows"] <= jnp.float32(0.0))
                )
                g_scaled = jax.tree.map(lambda g: g * eff_mult, g_raw)
                cand_p, cand_opt, om = optimizer_step(
                    actor_params,
                    g_scaled,
                    actor_opt,
                    actor_cfg,
                    lr=lr * jnp.float32(opd_buf_lr_scale),
                    region_b_wd=0.0,
                    rl_cfg=rl_cfg,
                    muon_wd=0.0,
                    pion_active_override=pion_ov,
                    hb_active_override=hb_ov,
                    region_a_lr_mult=region_a_lr_mult,
                    reset_muon_m=reset_muon_m,
                    v73_new_layer_lr_mult=v73_new_layer_lr_mult,
                    **actor_opt_extra_kw,
                )
                new_p = jax.tree.map(
                    lambda old, new: jnp.where(skip_step, old, new), actor_params, cand_p
                )
                new_opt = jax.tree.map(
                    lambda old, new: jnp.where(skip_step, old, new), actor_opt, cand_opt
                )
                out_aux = {
                    "opd_buf_loss": b_aux["loss_opd_buf"],
                    "opd_buf_grad_ratio": jnp.where(skip_step, jnp.float32(0.0), eff_ratio),
                    "opd_buf_raw_grad_ratio": raw_ratio,
                    "opd_buf_kl_drift": kl_drift,
                    "opd_buf_ov_retention": b_aux["opd_buf_ov_retention"],
                    "opd_buf_top1_overlap": b_aux["opd_buf_top1_overlap"],
                    "opd_buf_q_ev_lift": b_aux["opd_buf_q_ev_lift"],
                    "opd_buf_fkl_ov": b_aux["opd_buf_fkl_ov"],
                    "opd_buf_kl_anc": b_aux["opd_buf_kl_anc"],
                    "opd_buf_active_rows": b_aux["opd_buf_active_rows"],
                    "opd_buf_skipped": skip_step.astype(jnp.float32),
                }
                return new_p, new_opt, out_aux, om.nonfinite & (~skip_step)

            return _actor_opd_buf_step_impl

        actor_opd_buf_step = _make_actor_opd_buf_step_fn(None, None)
        make_actor_opd_buf_step_phase = _make_actor_opd_buf_step_fn
    return ActorOpdBufFns(
        actor_opd_buf_step=actor_opd_buf_step,
        make_actor_opd_buf_step_phase=make_actor_opd_buf_step_phase,
    )
