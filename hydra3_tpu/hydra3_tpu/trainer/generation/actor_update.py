from __future__ import annotations

import time
from typing import Any

import jax
import numpy as np

from ..league_metrics_helpers import _put_tuple
from ..misc_helpers import _actor_minibatch_group_indices
from .kl_rollback import (
    KLRollbackRepeatError,
    _get_post_step_kl_probe_fn,
    _get_snapshot_actor_opt_fn,
    enqueue_kl_rollback_probe,
    resolve_pending_kl_rollback,
)
from .state import GenerationState

__all__ = [
    "KLRollbackRepeatError",
    "_get_post_step_kl_probe_fn",
    "run_actor_update",
]


def run_actor_update(self, ctx: GenerationState) -> None:
    if not ctx.sched["critic_only"]:
        # Release actor_p cache aliases before donated actor_mb_step / actor_apply_accum_opt!
        ctx.will_donate_actor = (
            ctx.rl_cfg.actor_accum_gens <= 1
            or (self._actor_accum_count + 1) >= ctx.rl_cfg.actor_accum_gens
        )
        if ctx.will_donate_actor:
            self._actor_infer_cache = None
            self._actor_ro_cache = None
        ctx.actor_inf = None
        ctx.actor_ro = None
        ctx.opp_ro_gen_cache.clear()

        ctx.need_kuba_ep0 = bool(ctx.rl_cfg.kuba_baseline and (not ctx.rl_cfg.dr_control_variate))
        ctx.has_abc_extra = bool(self._use_actor_qpub or self._use_actor_vh_priv)
        ctx.actor_qpub_active_d = (
            (
                self._true_d
                if (int(ctx.gen) > max(int(ctx.rl_cfg.critic_warmup_gens), 40))
                else self._false_d
            )
            if ctx.has_abc_extra
            else None
        )
        ctx.use_actor_extra = bool(
            ctx.rl_cfg.adaptive_dr_cstar
            or (ctx.rl_cfg.adv_spread_filter_q > 0.0)
            or self._use_dynamic_clip
            or ctx.need_kuba_ep0
            or self._has_opd
            or self._use_dynamic_kl_ema
            or self._use_dynamic_reading_w
            or self._use_dynamic_fwd_kl_scale
            or self._use_pion_warmup
            or self._use_v73_lr_mult
            or (ctx.actor_l2_init_in is not None)
            or ctx.has_abc_extra
        )
        ctx.actor_lr_mult_used = float(self._actor_lr_rollback_mult)
        ctx.a_scalars_np = (
            np.float32(float(ctx.sched["actor_lr"]) * float(ctx.actor_lr_mult_used)),
            np.float32(ctx.sched["alpha_q"]),
            np.float32(ctx.sched["ent_scale"]),
            np.float32(ctx.sched["kl_unif"]),
            np.float32(ctx.sched["clip_lo"]),
            np.float32(ctx.sched["clip_hi"]),
            np.float32(ctx.sched["kl_ema_beta"]),
            np.float32(ctx.sched["reading_target_weight"]),
            np.float32(ctx.sched["kl_unif_fwd_scale"]),
        )
        if ctx.rl_cfg.adaptive_dr_cstar:
            ctx.a_put = _put_tuple(ctx.a_scalars_np + (self._cstar_cat_np.copy(),), self._sharding)
            (
                ctx.a_lr,
                ctx.a_aq,
                ctx.a_es,
                ctx.a_ku,
                ctx.clip_lo_d,
                ctx.clip_hi_d,
                ctx.a_ke,
                ctx.a_rw,
                ctx.a_fks,
                ctx.cstar_cat_d,
            ) = ctx.a_put
        else:
            (
                ctx.a_lr,
                ctx.a_aq,
                ctx.a_es,
                ctx.a_ku,
                ctx.clip_lo_d,
                ctx.clip_hi_d,
                ctx.a_ke,
                ctx.a_rw,
                ctx.a_fks,
            ) = _put_tuple(ctx.a_scalars_np, self._sharding)
            ctx.cstar_cat_d = None
        ctx.mb_ident_indices = self._mb_grp_indices_ident_d
        kl_rb_thr = float(getattr(ctx.rl_cfg, "max_cohort_kl_rollback", 0.0))
        do_kl_rb = kl_rb_thr > 0.0
        pre_actor_p: Any = None
        pre_actor_opt: Any = None
        pre_actor_opt_steps = int(self.actor_opt_steps)
        pre_actor_pion_inited = bool(self._actor_pion_inited)
        if do_kl_rb:
            if bool(ctx.will_donate_actor):
                pre_actor_p, pre_actor_opt = _get_snapshot_actor_opt_fn(self)(
                    ctx.actor_p, ctx.actor_opt
                )
            else:
                pre_actor_p = ctx.actor_p
                pre_actor_opt = ctx.actor_opt

        if ctx.rl_cfg.actor_accum_gens > 1:
            ctx.abc_grad_tail = (
                (
                    ctx.priv_q_rk4_probs_all,
                    ctx.priv_v_rk4_probs_all,
                    ctx.priv_v_hlg_probs_all,
                    ctx.actor_qpub_active_d,
                )
                if ctx.has_abc_extra
                else ()
            )
            ctx.extra_grad_tuple = (
                (
                    ctx.cstar_cat_d,
                    ctx.adv_spread_thr_d,
                    ctx.clip_lo_d if self._use_dynamic_clip else None,
                    ctx.clip_hi_d if self._use_dynamic_clip else None,
                    self._true_d if ctx.need_kuba_ep0 else None,
                    ctx.v_state_all if ctx.rl_cfg.adaptive_dr_cstar else None,
                    ctx.opd_targets_all,
                    ctx.a_ke if self._use_dynamic_kl_ema else None,
                    ctx.a_rw if self._use_dynamic_reading_w else None,
                    ctx.a_fks if self._use_dynamic_fwd_kl_scale else None,
                )
                + ctx.abc_grad_tail
                if ctx.use_actor_extra
                else ()
            )
            ctx.si_actor_kw = (
                {"si_batch_all": ctx.si_batch_all} if ctx.si_batch_all is not None else {}
            )
            if (ctx.ks_teacher_logp_all is not None) and (ctx.ks_beta_d is not None):
                ctx.g_gen, ctx.mb_aux = self._actor_grad_only(
                    ctx.actor_p,
                    ctx.pkts_all,
                    ctx.ch_local_all,
                    ctx.old_all,
                    ctx.ema_all,
                    ctx.q_all,
                    ctx.hero_all,
                    ctx.adv_all,
                    ctx.rk4_all,
                    ctx.hlg_all,
                    ctx.hlgm_all,
                    ctx.mb_ident_indices[0],
                    ctx.a_aq,
                    ctx.a_es,
                    ctx.a_ku,
                    *ctx.extra_grad_tuple,
                    ks_teacher_logp_all=ctx.ks_teacher_logp_all,
                    ks_beta=ctx.ks_beta_d,
                    **ctx.si_actor_kw,
                )
            else:
                ctx.g_gen, ctx.mb_aux = self._actor_grad_only(
                    ctx.actor_p,
                    ctx.pkts_all,
                    ctx.ch_local_all,
                    ctx.old_all,
                    ctx.ema_all,
                    ctx.q_all,
                    ctx.hero_all,
                    ctx.adv_all,
                    ctx.rk4_all,
                    ctx.hlg_all,
                    ctx.hlgm_all,
                    ctx.mb_ident_indices[0],
                    ctx.a_aq,
                    ctx.a_es,
                    ctx.a_ku,
                    *ctx.extra_grad_tuple,
                    **ctx.si_actor_kw,
                )
            ctx.ep0_init_kl = ctx.mb_aux["approx_kl"]
            if ctx.rl_cfg.adaptive_dr_cstar:
                ctx.cstar_nums.append(ctx.mb_aux["cstar_num4"])
                ctx.cstar_dens.append(ctx.mb_aux["cstar_den4"])
            ctx.actor_aux_steps.append(
                {k: v for k, v in ctx.mb_aux.items() if k not in ("cstar_num4", "cstar_den4")}
                if ctx.rl_cfg.adaptive_dr_cstar
                else ctx.mb_aux
            )
            if self._actor_grad_accum is None:
                self._actor_grad_accum = ctx.g_gen
            else:
                self._actor_grad_accum = self._actor_grad_add(self._actor_grad_accum, ctx.g_gen)
            self._actor_accum_count += 1
            if self._actor_accum_count >= ctx.rl_cfg.actor_accum_gens:
                ctx.inv_k_d = jax.device_put(
                    np.float32(1.0 / float(self._actor_accum_count)), self._sharding
                )
                ctx.a_reset_m = (
                    (
                        self._true_d
                        if (ctx.pion_act_now and not self._actor_pion_inited)
                        else self._false_d
                    )
                    if self._use_pion_warmup
                    else None
                )
                if self._use_pion_warmup and ctx.pion_act_now and (not self._actor_pion_inited):
                    self._actor_pion_inited = True
                ctx.a_opt_extra = ctx._make_opt_tail(ctx.a_reset_m, ctx.actor_l2_init_in)
                (
                    ctx.actor_p,
                    ctx.actor_opt,
                    ctx.gn_e,
                    ctx.gna_e,
                    ctx.gnb_e,
                    ctx.nf_e,
                ) = ctx.actor_acc_opt_fn(
                    ctx.actor_p,
                    ctx.actor_opt,
                    self._actor_grad_accum,
                    ctx.inv_k_d,
                    ctx.a_lr,
                    *ctx.a_opt_extra,
                )
                self._actor_grad_accum = None
                self._actor_accum_count = 0
                self.actor_opt_steps += 1
                ctx.actor_stepped = True
                ctx.actor_gns.append(ctx.gn_e)
                ctx.actor_gnas.append(ctx.gna_e)
                ctx.actor_gnbs.append(ctx.gnb_e)
                ctx.actor_nfs.append(ctx.nf_e)
        else:
            for _omp_loop_42 in range(ctx.rl_cfg.ppo_epochs):
                ctx.ep = _omp_loop_42
                ctx.ep0_flag = (
                    (self._true_d if ctx.ep == 0 else self._false_d) if ctx.need_kuba_ep0 else None
                )
                if ctx.n_mb > 1:
                    ctx.ep_mb_indices = _put_tuple(
                        tuple(
                            _actor_minibatch_group_indices(
                                ctx.n_grp_total,
                                ctx.n_mb,
                                seed=self.seed,
                                gen=ctx.gen,
                                epoch=ctx.ep,
                            )
                        ),
                        self._sharding,
                    )
                else:
                    ctx.ep_mb_indices = ctx.mb_ident_indices
                for _omp_loop_43 in range(ctx.n_mb):
                    ctx.mb = _omp_loop_43
                    ctx.a_reset_m = (
                        (
                            self._true_d
                            if (ctx.pion_act_now and not self._actor_pion_inited)
                            else self._false_d
                        )
                        if self._use_pion_warmup
                        else None
                    )
                    if self._use_pion_warmup and ctx.pion_act_now and (not self._actor_pion_inited):
                        self._actor_pion_inited = True
                    ctx.a_opt_t = ctx._make_opt_tail(ctx.a_reset_m, ctx.actor_l2_init_in)
                    if ctx.has_abc_extra:
                        ctx.a_opt_t = (
                            ctx.a_opt_t
                            + (None,) * max(0, 4 - len(ctx.a_opt_t))
                            + (
                                ctx.priv_q_rk4_probs_all,
                                ctx.priv_v_rk4_probs_all,
                                ctx.priv_v_hlg_probs_all,
                                ctx.actor_qpub_active_d,
                            )
                        )
                    ctx.extra_tuple = (
                        (
                            ctx.cstar_cat_d,
                            ctx.adv_spread_thr_d,
                            ctx.clip_lo_d if self._use_dynamic_clip else None,
                            ctx.clip_hi_d if self._use_dynamic_clip else None,
                            ctx.ep0_flag,
                            ctx.v_state_all if ctx.rl_cfg.adaptive_dr_cstar else None,
                            ctx.opd_targets_all,
                            ctx.a_ke if self._use_dynamic_kl_ema else None,
                            ctx.a_rw if self._use_dynamic_reading_w else None,
                            ctx.a_fks if self._use_dynamic_fwd_kl_scale else None,
                        )
                        + ctx.a_opt_t
                        if ctx.use_actor_extra
                        else ()
                    )
                    ctx.si_actor_kw_mb = (
                        {"si_batch_all": ctx.si_batch_all} if ctx.si_batch_all is not None else {}
                    )
                    if (ctx.ks_teacher_logp_all is not None) and (ctx.ks_beta_d is not None):
                        (
                            ctx.actor_p,
                            ctx.actor_opt,
                            ctx.mb_aux,
                            ctx.gn_e,
                            ctx.gna_e,
                            ctx.gnb_e,
                            ctx.nf_e,
                        ) = ctx.actor_mb_fn(
                            ctx.actor_p,
                            ctx.actor_opt,
                            ctx.pkts_all,
                            ctx.ch_local_all,
                            ctx.old_all,
                            ctx.ema_all,
                            ctx.q_all,
                            ctx.hero_all,
                            ctx.adv_all,
                            ctx.rk4_all,
                            ctx.hlg_all,
                            ctx.hlgm_all,
                            ctx.ep_mb_indices[ctx.mb],
                            ctx.a_aq,
                            ctx.a_es,
                            ctx.a_ku,
                            ctx.a_lr,
                            *ctx.extra_tuple,
                            ks_teacher_logp_all=ctx.ks_teacher_logp_all,
                            ks_beta=ctx.ks_beta_d,
                            **ctx.si_actor_kw_mb,
                        )
                    else:
                        (
                            ctx.actor_p,
                            ctx.actor_opt,
                            ctx.mb_aux,
                            ctx.gn_e,
                            ctx.gna_e,
                            ctx.gnb_e,
                            ctx.nf_e,
                        ) = ctx.actor_mb_fn(
                            ctx.actor_p,
                            ctx.actor_opt,
                            ctx.pkts_all,
                            ctx.ch_local_all,
                            ctx.old_all,
                            ctx.ema_all,
                            ctx.q_all,
                            ctx.hero_all,
                            ctx.adv_all,
                            ctx.rk4_all,
                            ctx.hlg_all,
                            ctx.hlgm_all,
                            ctx.ep_mb_indices[ctx.mb],
                            ctx.a_aq,
                            ctx.a_es,
                            ctx.a_ku,
                            ctx.a_lr,
                            *ctx.extra_tuple,
                            **ctx.si_actor_kw_mb,
                        )
                    if ctx.ep == 0 and ctx.mb == 0:
                        ctx.ep0_init_kl = ctx.mb_aux["approx_kl"]
                    if ctx.rl_cfg.adaptive_dr_cstar and ctx.ep == 0:
                        ctx.cstar_nums.append(ctx.mb_aux["cstar_num4"])
                        ctx.cstar_dens.append(ctx.mb_aux["cstar_den4"])
                    self.actor_opt_steps += 1
                    ctx.actor_stepped = True
                    ctx.actor_aux_steps.append(
                        {
                            k: v
                            for k, v in ctx.mb_aux.items()
                            if k not in ("cstar_num4", "cstar_den4")
                        }
                        if ctx.rl_cfg.adaptive_dr_cstar
                        else ctx.mb_aux
                    )
                    ctx.actor_gns.append(ctx.gn_e)
                    ctx.actor_gnas.append(ctx.gna_e)
                    ctx.actor_gnbs.append(ctx.gnb_e)
                    ctx.actor_nfs.append(ctx.nf_e)

        if do_kl_rb:
            enqueue_kl_rollback_probe(
                self,
                ctx,
                kl_rb_thr=kl_rb_thr,
                pre_actor_p=pre_actor_p,
                pre_actor_opt=pre_actor_opt,
                pre_actor_opt_steps=pre_actor_opt_steps,
                pre_actor_pion_inited=pre_actor_pion_inited,
            )
            pre_actor_p = None
            pre_actor_opt = None
        elif ctx.actor_stepped and self._consecutive_kl_rollbacks:
            self._consecutive_kl_rollbacks = 0

        has_opd_buf_step = bool(
            self._has_opd_buffer
            and (self._opd_buffer is not None)
            and (ctx.actor_opd_buf_fn is not None)
        )
        if has_opd_buf_step:
            # OPD buffer step donates ctx.actor_p/ctx.actor_opt, so resolve pending KL rollback now.
            resolve_pending_kl_rollback(self, ctx)

        # Stage S3 Periodic-Refresh Semi-Online Buffer-OPD consumer (1 dense microbatch/gen)
        if has_opd_buf_step and ctx.actor_stepped:
            ctx.t_ob0 = time.perf_counter()
            ctx.b_opd_sz = max(1, int(getattr(ctx.rl_cfg, "opd_buffer_batch_size", 512)))
            ctx.buf_batch = self._opd_buffer.sample_batch(ctx.b_opd_sz)
            ctx.opd_buf_tel = self._opd_buffer.telemetry()
            if ctx.buf_batch is not None:
                ctx.buf_raw = (
                    ctx.buf_batch["tok_pub_u16"],
                    ctx.buf_batch["events_u32"],
                    ctx.buf_batch["event_lens"],
                    ctx.buf_batch["desc_bk"],
                    ctx.buf_batch["legal_counts"],
                    ctx.buf_batch["sigma_star"],
                    ctx.buf_batch["q_completed"],
                    ctx.buf_batch["old_logits"],
                    ctx.buf_batch["override_mask"],
                    ctx.buf_batch["dq_gain"],
                    ctx.buf_batch["gamma_purif"],
                    ctx.buf_batch["valid_row_mask"],
                )
                ctx.has_ob_ext = bool(self._has_tok_ext and ("tok_ext_u16" in ctx.buf_batch))
                ctx.has_ob_cf = bool(self._has_cand_feat and ("cand_feat_u16" in ctx.buf_batch))
                if ctx.has_ob_ext:
                    ctx.buf_raw = ctx.buf_raw + (ctx.buf_batch["tok_ext_u16"],)
                if ctx.has_ob_cf:
                    ctx.buf_raw = ctx.buf_raw + (ctx.buf_batch["cand_feat_u16"],)
                ctx.buf_dev = _put_tuple(ctx.buf_raw, self._sharding)
                ctx.ob_ext_d = ctx.buf_dev[12] if ctx.has_ob_ext else None
                ctx.ob_cf_d = ctx.buf_dev[12 + int(ctx.has_ob_ext)] if ctx.has_ob_cf else None
                ctx.pg_gn_ref = ctx.actor_gns[-1] if ctx.actor_gns else self._zero_f32_d
                if ctx.has_ob_ext or ctx.has_ob_cf or self._use_v73_lr_mult:
                    ctx.actor_p, ctx.actor_opt, ctx.opd_buf_aux, ctx.nf_ob = ctx.actor_opd_buf_fn(
                        ctx.actor_p,
                        ctx.actor_opt,
                        *ctx.buf_dev[:12],
                        ctx.pg_gn_ref,
                        ctx.a_lr,
                        region_a_lr_mult=ctx.pion_ramp_d if self._use_pion_warmup else None,
                        reset_muon_m=self._false_d if self._use_pion_warmup else None,
                        tok_ext_u16=ctx.ob_ext_d,
                        cand_feat_u16=ctx.ob_cf_d,
                        v73_new_layer_lr_mult=ctx.v73_lr_mult_d,
                    )
                else:
                    ctx.ob_opt_extra = (
                        (ctx.pion_ramp_d, self._false_d) if self._use_pion_warmup else ()
                    )
                    ctx.actor_p, ctx.actor_opt, ctx.opd_buf_aux, ctx.nf_ob = ctx.actor_opd_buf_fn(
                        ctx.actor_p,
                        ctx.actor_opt,
                        *ctx.buf_dev,
                        ctx.pg_gn_ref,
                        ctx.a_lr,
                        *ctx.ob_opt_extra,
                    )
                ctx.actor_nfs.append(ctx.nf_ob)
                ctx.buf_dev = None
                ctx.buf_batch = None
            ctx.t_opd_buf_s = time.perf_counter() - ctx.t_ob0
    elif self._has_opd_buffer and (self._opd_buffer is not None):
        self._opd_buffer.poll()
        ctx.opd_buf_tel = self._opd_buffer.telemetry()
