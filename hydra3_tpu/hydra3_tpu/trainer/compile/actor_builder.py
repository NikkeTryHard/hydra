from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax

from ...model import ParamsDict
from ...optim import OptState, optimizer_step
from ...rl_loss import SingleIntervActorBatch
from ..constants_sampling import _fn_accepts_kwarg
from ..packets import OpdTargetsAll, PackedRolloutGroup
from .compiled_fns import CompileInputs


@dataclass
class ActorBuilderFns:
    actor_apply_accum_opt_fn: Any
    actor_grad_add_fn: Any
    actor_grad_only_fn: Any
    actor_mb_step_fn: Any
    actor_opt_extra_kw: dict[str, Any]
    critic_l2_init_wd: float
    make_actor_mb_step_phase: Any
    make_actor_apply_accum_opt_phase: Any


def build_actor_builder(
    inputs: CompileInputs,
    *,
    _actor_accum_grads_impl: Any,
    actor_cfg: Any,
    eff_actor_rb_wd: Any,
    rl_cfg: Any,
) -> ActorBuilderFns:
    actor_l2_init_wd = inputs._actor_l2_init_wd
    critic_l2_init_wd = inputs._critic_l2_init_wd
    actor_opt_extra_kw: dict[str, Any] = (
        {"core_muon_lr_mult": inputs._core_muon_lr_mult}
        if _fn_accepts_kwarg(optimizer_step, "core_muon_lr_mult")
        else {}
    )

    def _make_actor_mb_step_fn(
        pion_ov: bool | None = None,
        hb_ov: bool | None = None,
    ):
        @jax.jit(donate_argnums=(0, 1))
        def _actor_mb_step_impl(
            actor_params: ParamsDict,
            actor_opt: OptState,
            pkts_all: PackedRolloutGroup,  # [n_grp_total, B_micro, ...]
            ch_local_all: jax.Array,  # [n_grp_total, B_micro] i32
            old_all: jax.Array,  # [n_grp_total, B_micro, 32]
            ema_all: jax.Array,  # [n_grp_total, B_micro, 32]
            q_all: jax.Array,  # [n_grp_total, B_micro, 32]
            hero_all: jax.Array,  # [n_grp_total, B_micro]
            adv_all: jax.Array,  # [n_grp_total, B_micro]
            rk4_all: jax.Array,  # [n_grp_total, B_micro, 4, 4]
            hlg_all: jax.Array,  # [n_grp_total, B_micro]
            hlgm_all: jax.Array,  # [n_grp_total, B_micro]
            mb_start: jax.Array,  # scalar i32 (mb * n_grp_mb)
            alpha_q: jax.Array,
            ent_scale: jax.Array,
            kl_unif: jax.Array,
            lr: jax.Array,
            cstar_cat: jax.Array | None = None,
            adv_spread_thr: jax.Array | None = None,
            clip_lo: jax.Array | None = None,
            clip_hi: jax.Array | None = None,
            is_on_policy_ep0: jax.Array | None = None,
            v_state_all: jax.Array | None = None,
            opd_targets_all: OpdTargetsAll | None = None,
            kl_ema_cur: jax.Array | None = None,
            reading_w_cur: jax.Array | None = None,
            kl_unif_fwd_scale: jax.Array | None = None,
            region_a_lr_mult: jax.Array | None = None,
            reset_muon_m: jax.Array | None = None,
            v73_new_layer_lr_mult: jax.Array | None = None,
            l2_init_params: ParamsDict | None = None,
            priv_q_rank4_probs_all: jax.Array | None = None,
            priv_v_rank4_probs_all: jax.Array | None = None,
            priv_v_hlg_probs_all: jax.Array | None = None,
            actor_qpub_active: jax.Array | None = None,
            *,
            ks_teacher_logp_all: jax.Array | None = None,
            ks_beta: jax.Array | None = None,
            si_batch_all: SingleIntervActorBatch | None = None,
        ):
            """Zero-copy lax.scan microbatch accumulation + hoisted 2x3L stack/unstack + optimizer."""
            g_acc_flat, mb_aux = _actor_accum_grads_impl(
                actor_params,
                pkts_all,
                ch_local_all,
                old_all,
                ema_all,
                q_all,
                hero_all,
                adv_all,
                rk4_all,
                hlg_all,
                hlgm_all,
                mb_start,
                alpha_q,
                ent_scale,
                kl_unif,
                cstar_cat=cstar_cat,
                adv_spread_thr=adv_spread_thr,
                clip_lo=clip_lo,
                clip_hi=clip_hi,
                is_on_policy_ep0=is_on_policy_ep0,
                v_state_all=v_state_all,
                opd_targets_all=opd_targets_all,
                kl_ema_cur=kl_ema_cur,
                reading_w_cur=reading_w_cur,
                kl_unif_fwd_scale=kl_unif_fwd_scale,
                priv_q_rank4_probs_all=priv_q_rank4_probs_all,
                priv_v_rank4_probs_all=priv_v_rank4_probs_all,
                priv_v_hlg_probs_all=priv_v_hlg_probs_all,
                actor_qpub_active=actor_qpub_active,
                ks_teacher_logp_all=ks_teacher_logp_all,
                ks_beta=ks_beta,
                si_batch_all=si_batch_all,
            )
            new_p, new_opt, om = optimizer_step(
                actor_params,
                g_acc_flat,
                actor_opt,
                actor_cfg,
                lr=lr,
                region_b_wd=eff_actor_rb_wd,
                rl_cfg=rl_cfg,
                pion_active_override=pion_ov,
                hb_active_override=hb_ov,
                region_a_lr_mult=region_a_lr_mult,
                reset_muon_m=reset_muon_m,
                v73_new_layer_lr_mult=v73_new_layer_lr_mult,
                l2_init_params=(l2_init_params if actor_l2_init_wd > 0.0 else None),
                l2_init_wd=actor_l2_init_wd,
                **actor_opt_extra_kw,
            )
            return (
                new_p,
                new_opt,
                mb_aux,
                om.grad_norm_total,
                om.grad_norm_region_a,
                om.grad_norm_region_b,
                om.nonfinite,
            )

        return _actor_mb_step_impl

    actor_mb_step_fn = _make_actor_mb_step_fn(None, None)

    @jax.jit
    def actor_grad_only_fn(
        actor_params: ParamsDict,
        pkts_all: PackedRolloutGroup,
        ch_local_all: jax.Array,
        old_all: jax.Array,
        ema_all: jax.Array,
        q_all: jax.Array,
        hero_all: jax.Array,
        adv_all: jax.Array,
        rk4_all: jax.Array,
        hlg_all: jax.Array,
        hlgm_all: jax.Array,
        mb_start: jax.Array,
        alpha_q: jax.Array,
        ent_scale: jax.Array,
        kl_unif: jax.Array,
        cstar_cat: jax.Array | None = None,
        adv_spread_thr: jax.Array | None = None,
        clip_lo: jax.Array | None = None,
        clip_hi: jax.Array | None = None,
        is_on_policy_ep0: jax.Array | None = None,
        v_state_all: jax.Array | None = None,
        opd_targets_all: OpdTargetsAll | None = None,
        kl_ema_cur: jax.Array | None = None,
        reading_w_cur: jax.Array | None = None,
        kl_unif_fwd_scale: jax.Array | None = None,
        priv_q_rank4_probs_all: jax.Array | None = None,
        priv_v_rank4_probs_all: jax.Array | None = None,
        priv_v_hlg_probs_all: jax.Array | None = None,
        actor_qpub_active: jax.Array | None = None,
        *,
        ks_teacher_logp_all: jax.Array | None = None,
        ks_beta: jax.Array | None = None,
        si_batch_all: SingleIntervActorBatch | None = None,
    ):
        """Pure 1-step on-policy actor gradient accumulation helper for actor_accum_gens > 1."""
        return _actor_accum_grads_impl(
            actor_params,
            pkts_all,
            ch_local_all,
            old_all,
            ema_all,
            q_all,
            hero_all,
            adv_all,
            rk4_all,
            hlg_all,
            hlgm_all,
            mb_start,
            alpha_q,
            ent_scale,
            kl_unif,
            cstar_cat=cstar_cat,
            adv_spread_thr=adv_spread_thr,
            clip_lo=clip_lo,
            clip_hi=clip_hi,
            is_on_policy_ep0=is_on_policy_ep0,
            v_state_all=v_state_all,
            opd_targets_all=opd_targets_all,
            kl_ema_cur=kl_ema_cur,
            reading_w_cur=reading_w_cur,
            kl_unif_fwd_scale=kl_unif_fwd_scale,
            priv_q_rank4_probs_all=priv_q_rank4_probs_all,
            priv_v_rank4_probs_all=priv_v_rank4_probs_all,
            priv_v_hlg_probs_all=priv_v_hlg_probs_all,
            actor_qpub_active=actor_qpub_active,
            ks_teacher_logp_all=ks_teacher_logp_all,
            ks_beta=ks_beta,
            si_batch_all=si_batch_all,
        )

    def _make_actor_apply_accum_opt_fn(
        pion_ov: bool | None = None,
        hb_ov: bool | None = None,
    ):
        @jax.jit(donate_argnums=(0, 1))
        def _actor_apply_accum_opt_impl(
            actor_params: ParamsDict,
            actor_opt: OptState,
            g_accum: ParamsDict,
            inv_accum_k: jax.Array,
            lr: jax.Array,
            region_a_lr_mult: jax.Array | None = None,
            reset_muon_m: jax.Array | None = None,
            v73_new_layer_lr_mult: jax.Array | None = None,
            l2_init_params: ParamsDict | None = None,
        ):
            g_mean = jax.tree.map(lambda g: g * inv_accum_k, g_accum)
            new_p, new_opt, om = optimizer_step(
                actor_params,
                g_mean,
                actor_opt,
                actor_cfg,
                lr=lr,
                region_b_wd=eff_actor_rb_wd,
                rl_cfg=rl_cfg,
                pion_active_override=pion_ov,
                hb_active_override=hb_ov,
                region_a_lr_mult=region_a_lr_mult,
                reset_muon_m=reset_muon_m,
                v73_new_layer_lr_mult=v73_new_layer_lr_mult,
                l2_init_params=(l2_init_params if actor_l2_init_wd > 0.0 else None),
                l2_init_wd=actor_l2_init_wd,
                **actor_opt_extra_kw,
            )
            return (
                new_p,
                new_opt,
                om.grad_norm_total,
                om.grad_norm_region_a,
                om.grad_norm_region_b,
                om.nonfinite,
            )

        return _actor_apply_accum_opt_impl

    actor_apply_accum_opt_fn = _make_actor_apply_accum_opt_fn(None, None)

    @jax.jit
    def actor_grad_add_fn(g_acc: ParamsDict, g_new: ParamsDict) -> ParamsDict:
        return jax.tree.map(lambda a, b: a + b, g_acc, g_new)

    return ActorBuilderFns(
        actor_apply_accum_opt_fn=actor_apply_accum_opt_fn,
        actor_grad_add_fn=actor_grad_add_fn,
        actor_grad_only_fn=actor_grad_only_fn,
        actor_mb_step_fn=actor_mb_step_fn,
        actor_opt_extra_kw=actor_opt_extra_kw,
        critic_l2_init_wd=critic_l2_init_wd,
        make_actor_mb_step_phase=_make_actor_mb_step_fn,
        make_actor_apply_accum_opt_phase=_make_actor_apply_accum_opt_fn,
    )
