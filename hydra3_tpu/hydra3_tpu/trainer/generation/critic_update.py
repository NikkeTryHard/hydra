from __future__ import annotations

import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ...optim import edm2_power_ema_beta
from ..league_metrics_helpers import _put_one, _put_tuple
from ..misc_helpers import eval_ema_warmup_beta
from .kl_rollback import resolve_pending_kl_rollback
from .state import GenerationState


@jax.jit
def _mean_aux_steps_jit(
    steps: tuple[dict[str, jax.Array], ...],
) -> dict[str, jax.Array]:
    return jax.tree.map(lambda *xs: jnp.mean(jnp.stack(xs), axis=0), *steps)


def run_critic_update(self, ctx: GenerationState) -> None:
    ctx.t_cr0 = time.perf_counter()
    ctx.privq_p = ctx.state.privq
    ctx.privq_opt = ctx.state.privq_opt
    ctx.privq_gns = []
    ctx.privq_gnas = []
    ctx.privq_gnbs = []
    ctx.privq_nfs = []
    ctx.crit_aux = {}
    ctx.tv_aux = {}
    ctx.fork_aux = {}
    tv_aux_steps: list[dict[str, Any]] = []
    ctx.route_fork_to_replay = bool(
        ctx.eff_critic_epochs == 1
        and ctx.n_mb == 1
        and ctx.tv_active
        and ctx.rl_cfg.critic_replay_gens > 0
        and ctx.rl_cfg.critic_replay_passes >= 1
        and self._replay_ring.num_gens >= 2
        and (ctx.fork_batch is not None)
    )
    ctx.pure_tv_critic = float(getattr(ctx.rl_cfg, "critic_rollout_weight", 1.0)) <= 0.0
    ctx.crit_slab_in = None if self._can_skip_crit_slab_pure_tv else ctx.crit_source_slab
    for _omp_loop_47 in range(ctx.eff_critic_epochs):
        ctx.ep = _omp_loop_47
        for _omp_loop_48 in range(ctx.n_mb):
            ctx.mb = _omp_loop_48
            ctx.has_fork_here = (
                (ctx.fork_batch is not None)
                and (not ctx.route_fork_to_replay)
                and (ctx.ep == 0)
                and (ctx.mb == 0)
            )
            ctx.has_tv_here = ctx.tv_active and (
                bool(getattr(ctx.rl_cfg, "tv_every_mb", False))
                or ((ctx.ep == ctx.eff_critic_epochs - 1) and (ctx.mb == ctx.n_mb - 1))
            )
            if ctx.pure_tv_critic and (not ctx.has_tv_here) and (not ctx.has_fork_here):
                continue
            if ctx.has_tv_here or ctx.rl_cfg.s3_privq_replay:
                ctx.rng_key, ctx.tv_key = jax.random.split(ctx.rng_key)
            else:
                ctx.tv_key = ctx.rng_key

            ctx.extra_g_in = ctx.zero_extra_grads
            ctx.has_extra_here = False
            if ctx.has_fork_here:
                assert ctx.fork_batch is not None
                ctx.fk_g, ctx.fork_aux = self._fork_grad_fn(
                    ctx.privq_p, ctx.fork_batch, ctx.fork_w_d
                )
                ctx.extra_g_in = ctx.fk_g
                ctx.has_extra_here = True
            tv_aux_sep: dict[str, Any] | None = None
            if ctx.has_tv_here and self._use_separate_tv:
                assert ctx.tv_ring_dev is not None
                ctx.tv_g, tv_aux_sep = self._tv_separate_grad_fn(
                    ctx.privq_p,
                    ctx.tv_ring_dev,
                    ctx.tv_fill_d,
                    ctx.tv_key,
                    ctx.tv_np_onpol_d,
                    ctx.tv_w_d,
                )
                if ctx.has_extra_here and ctx.extra_g_in is not None:
                    ctx.extra_g_in = jax.tree.map(lambda a, b: a + b, ctx.extra_g_in, ctx.tv_g)
                else:
                    ctx.extra_g_in = ctx.tv_g
                ctx.has_extra_here = True

            ctx.tv_flag_in = ctx.true_d if ctx.has_tv_here else ctx.false_d
            ctx.extra_flag_in = ctx.true_d if ctx.has_extra_here else ctx.false_d
            ctx.c_reset_m = (
                (ctx.true_d if (ctx.pion_act_now and not self._critic_pion_inited) else ctx.false_d)
                if self._use_pion_warmup
                else None
            )
            if self._use_pion_warmup and ctx.pion_act_now and (not self._critic_pion_inited):
                self._critic_pion_inited = True
            ctx.c_opt_extra = ctx._make_opt_tail(ctx.c_reset_m, ctx.critic_l2_init_in)
            if ctx.draw_cv37_onpol_bundle is not None:
                ctx.c_opt_extra = (
                    ctx.c_opt_extra
                    + (None,) * max(0, 4 - len(ctx.c_opt_extra))
                    + (ctx.draw_cv37_onpol_bundle + (ctx.onpol_slot_start_d,),)
                )

            (
                ctx.privq_p,
                ctx.privq_opt,
                ctx.crit_aux,
                ctx.tv_aux_step,
                ctx.gn_c,
                ctx.gna_c,
                ctx.gnb_c,
                ctx.nf_c,
            ) = ctx.critic_mb_fn(
                ctx.privq_p,
                ctx.privq_opt,
                ctx.crit_slab_in,
                ctx.onpol_mb_indices[ctx.mb],
                ctx.c_lr,
                ctx.tv_ring_dev if self._use_unified_tv else None,
                ctx.tv_fill_d,
                ctx.tv_flag_in,
                ctx.tv_key,
                ctx.tv_np_onpol_d,
                ctx.tv_w_d,
                ctx.extra_g_in if self._has_extra_grad_input else None,
                ctx.extra_flag_in,
                *ctx.c_opt_extra,
            )
            ctx.extra_g_in = None
            if ctx.has_tv_here:
                tv_aux_cur = ctx.tv_aux_step if self._use_unified_tv else tv_aux_sep
                if tv_aux_cur:
                    tv_aux_steps.append(tv_aux_cur)
                self.tv_opt_steps += 1
            self.critic_opt_steps += 1
            ctx.privq_gns.append(ctx.gn_c)
            ctx.privq_gnas.append(ctx.gna_c)
            ctx.privq_gnbs.append(ctx.gnb_c)
            ctx.privq_nfs.append(ctx.nf_c)
    if tv_aux_steps:
        ctx.tv_aux = (
            tv_aux_steps[0] if len(tv_aux_steps) == 1 else _mean_aux_steps_jit(tuple(tv_aux_steps))
        )
        if ctx.pure_tv_critic and ctx.tv_aux:
            pure_vhead = (
                float(getattr(ctx.rl_cfg, "q_rk4_weight", 0.0)) <= 0.0
                and float(getattr(ctx.rl_cfg, "q_mse_weight", 0.0)) <= 0.0
            )
            ctx.crit_aux = {
                **ctx.crit_aux,
                "q_act_rk4_ce": ctx.tv_aux["tv_q_rk4_ce"],
                "v_rk4_ce": ctx.tv_aux["tv_v_rk4_ce"],
                "q_mse": ctx.tv_aux["tv_q_mse"],
                "critic_ev": ctx.tv_aux["tv_critic_ev"],
                "critic_bias": ctx.tv_aux["tv_critic_bias"],
                "loss_critic": (
                    ctx.tv_aux["tv_v_rk4_ce"] if pure_vhead else ctx.tv_aux["tv_q_rk4_ce"]
                ),
            }
    if (
        ctx.rl_cfg.critic_replay_gens > 0
        and ctx.rl_cfg.critic_replay_passes > 0
        and self._replay_ring.num_gens >= 2
    ):
        for _omp_loop_49 in range(ctx.rl_cfg.critic_replay_passes):
            ctx.rp_i = _omp_loop_49
            ctx.r_idx = self._replay_ring.sample_indices(
                ctx.n_crit_grp_mb,
                seed=self.seed + ctx.gen * 9973 + ctx.rp_i * 131,
                device=self.device,
            )
            ctx.has_fork_rp = ctx.route_fork_to_replay and (ctx.rp_i == 0)
            if ctx.pure_tv_critic and (not ctx.has_fork_rp):
                continue
            if ctx.has_fork_rp:
                assert ctx.fork_batch is not None
                ctx.fk_g_rp, ctx.fork_aux = self._fork_grad_fn(
                    ctx.privq_p, ctx.fork_batch, ctx.fork_w_d
                )
                ctx.extra_g_rp = ctx.fk_g_rp
                ctx.extra_flag_rp = ctx.true_d
            else:
                ctx.extra_g_rp = ctx.zero_extra_grads if self._has_extra_grad_input else None
                ctx.extra_flag_rp = ctx.false_d
            ctx.c_rp_extra = ctx._make_opt_tail(ctx.false_d, ctx.critic_l2_init_in)
            if ctx.draw_cv37_onpol_bundle is not None:
                ctx.c_rp_extra = (
                    ctx.c_rp_extra
                    + (None,) * max(0, 4 - len(ctx.c_rp_extra))
                    + (ctx.draw_cv37_onpol_bundle + (self._neg1_i32_d,),)
                )
            if ctx.rl_cfg.s3_privq_replay:
                ctx.rng_key, ctx.rp_rng_key = jax.random.split(ctx.rng_key)
            else:
                ctx.rp_rng_key = ctx.rng_key
            (
                ctx.privq_p,
                ctx.privq_opt,
                _,
                _,
                ctx.gn_r,
                ctx.gna_r,
                ctx.gnb_r,
                ctx.nf_r,
            ) = ctx.critic_mb_fn(
                ctx.privq_p,
                ctx.privq_opt,
                ctx.crit_slab_in,
                ctx.r_idx,
                ctx.c_lr,
                ctx.tv_ring_dev if self._use_unified_tv else None,
                ctx.tv_fill_d,
                ctx.false_d,
                ctx.rp_rng_key,
                ctx.tv_np_rep_d,
                ctx.tv_w_d,
                ctx.extra_g_rp if self._has_extra_grad_input else None,
                ctx.extra_flag_rp,
                *ctx.c_rp_extra,
            )
            ctx.extra_g_rp = None
            self.critic_opt_steps += 1
            ctx.privq_gns.append(ctx.gn_r)
            ctx.privq_gnas.append(ctx.gna_r)
            ctx.privq_gnbs.append(ctx.gnb_r)
            ctx.privq_nfs.append(ctx.nf_r)
    ctx.privq_stepped = len(ctx.privq_gns) > 0
    resolve_pending_kl_rollback(self, ctx)
    rl_cfg = ctx.rl_cfg
    stage_gen = ctx.stage_gen
    if (
        rl_cfg.singular_clip_every > 0
        and stage_gen > rl_cfg.nap_start_gen
        and (stage_gen % rl_cfg.singular_clip_every == 0)
    ):
        if ctx.actor_stepped and rl_cfg.nap_target in ("actor", "both"):
            ctx.actor_p = self._get_singular_clip_fn(is_privq=False)(ctx.actor_p)
        if ctx.privq_stepped and rl_cfg.nap_target in ("critic", "both"):
            ctx.privq_p = self._get_singular_clip_fn(is_privq=True)(ctx.privq_p)
    if (
        rl_cfg.nap_every > 0
        and stage_gen > rl_cfg.nap_start_gen
        and (stage_gen % rl_cfg.nap_every == 0)
    ):
        if (
            ctx.actor_stepped
            and ctx.rl_cfg.nap_target in ("actor", "both")
            and self._actor_nap_init_norms is not None
        ):
            ctx.nap_actor_fn = self._get_nap_project_fn(is_privq=False)
            if ctx.rl_cfg.nap_shrink_beta > 0.0:
                ctx.rng_key, ctx.nap_a_rng = jax.random.split(ctx.rng_key)
                ctx.actor_p = ctx.nap_actor_fn(
                    ctx.actor_p, self._actor_nap_init_norms, ctx.nap_a_rng
                )
            else:
                ctx.actor_p = ctx.nap_actor_fn(ctx.actor_p, self._actor_nap_init_norms)
        if (
            ctx.privq_stepped
            and ctx.rl_cfg.nap_target in ("critic", "both")
            and self._privq_nap_init_norms is not None
        ):
            ctx.nap_privq_fn = self._get_nap_project_fn(is_privq=True)
            if ctx.rl_cfg.nap_shrink_beta > 0.0:
                ctx.rng_key, ctx.nap_q_rng = jax.random.split(ctx.rng_key)
                ctx.privq_p = ctx.nap_privq_fn(
                    ctx.privq_p, self._privq_nap_init_norms, ctx.nap_q_rng
                )
            else:
                ctx.privq_p = ctx.nap_privq_fn(ctx.privq_p, self._privq_nap_init_norms)
    ctx.update_actor_ema = bool(ctx.actor_stepped)
    ctx.sync_kl_ref = self._should_sync_kl_ref(actor_stepped=ctx.actor_stepped, gen=ctx.gen)
    ctx.ref_reset_sync = bool(ctx.sync_kl_ref and ctx.rl_cfg.ref_reset_every > 0)
    if ctx.sync_kl_ref:
        self._actor_ema_ro_cache = None
        self._actor_ema_infer_cache = None
    self._privq_ro_cache = None
    self._privq_infer_cache = None
    self._privq_boot_infer_cache = None
    ctx.update_eval_ema = bool(
        ctx.rl_cfg.eval_ema_beta > 0.0 and self._actor_eval_ema is not None and ctx.actor_stepped
    )
    ctx.extra_leaves = [ctx.adv_mean_d, ctx.adv_std_d, ctx.ep0_init_kl]
    ctx.extra_spec = [
        ("adv_mean", None),
        ("adv_std", None),
        ("ep0_init_kl", None),
    ]
    if ctx.adv_spread_thr_d is not None:
        ctx.extra_leaves.append(ctx.adv_spread_thr_d)
        ctx.extra_spec.append(("adv_spread_thr", None))
    if (
        ctx.crn_beta_d is not None
        and ctx.crn_match_d is not None
        and ctx.crn_num_d is not None
        and ctx.crn_den_d is not None
    ):
        ctx.extra_leaves.append(ctx.crn_beta_d)
        ctx.extra_spec.append(("crn_loo_beta", None))
        ctx.extra_leaves.append(ctx.crn_match_d)
        ctx.extra_spec.append(("crn_loo_match_frac", None))
        ctx.extra_leaves.append(ctx.crn_num_d)
        ctx.extra_spec.append(("crn_loo_num", None))
        ctx.extra_leaves.append(ctx.crn_den_d)
        ctx.extra_spec.append(("crn_loo_den", None))
    if self._use_qboost_4seat and (ctx.opp_cv_cov_d is not None) and (ctx.opp_cv_var_d is not None):
        ctx.extra_leaves.append(ctx.opp_cv_cov_d)
        ctx.extra_spec.append(("opp_cv_cov", None))
        ctx.extra_leaves.append(ctx.opp_cv_var_d)
        ctx.extra_spec.append(("opp_cv_var", None))
    if self._use_single_interv and (ctx.si_stats_d is not None):
        ctx.extra_leaves.extend(ctx.si_stats_d)
        ctx.extra_spec.extend(
            [
                ("si_ess_frac", None),
                ("si_w_traj_max", None),
                ("si_trig_rate", None),
                ("si_elig_rate", None),
            ]
        )
    ctx.n_actor_aux_steps = len(ctx.actor_aux_steps)
    for _omp_loop_50 in enumerate(ctx.actor_aux_steps):
        (ctx.mb_idx_s, ctx.mb_d) = _omp_loop_50
        for _omp_loop_51 in sorted(ctx.mb_d):
            ctx.k = _omp_loop_51
            ctx.extra_leaves.append(ctx.mb_d[ctx.k])
            ctx.extra_spec.append(("actor_aux_step", f"{ctx.mb_idx_s}:{ctx.k}"))
    for _omp_loop_52 in (
        ("opd_buf_aux", ctx.opd_buf_aux),
        ("crit_aux", ctx.crit_aux),
        ("tv_aux", ctx.tv_aux),
        ("fork_aux", ctx.fork_aux),
    ):
        (ctx.d_name, ctx.d_obj) = _omp_loop_52
        for _omp_loop_53 in sorted(ctx.d_obj):
            ctx.k = _omp_loop_53
            ctx.extra_leaves.append(ctx.d_obj[ctx.k])
            ctx.extra_spec.append((ctx.d_name, ctx.k))
    ctx.update_edm2_ema = bool(self._enable_edm2_ema and ctx.actor_stepped)
    ctx.edm2_ema_0_in = None
    ctx.edm2_ema_1_in = None
    ctx.edm2_b0_d = None
    ctx.edm2_b1_d = None
    if ctx.update_edm2_ema:
        if self._actor_edm2_emas is None:
            self.set_edm2_actors([ctx.state.actor_ema, ctx.state.actor_ema], step=self._edm2_step)
        assert self._actor_edm2_emas is not None
        self._edm2_step += 1
        ctx.b0_e = edm2_power_ema_beta(self._edm2_step, self._edm2_gammas[0])
        ctx.b1_e = edm2_power_ema_beta(self._edm2_step, self._edm2_gammas[1])
        ctx.edm2_b0_d, ctx.edm2_b1_d = _put_tuple(
            (np.float32(ctx.b0_e), np.float32(ctx.b1_e)), self._sharding
        )
        ctx.edm2_ema_0_in, ctx.edm2_ema_1_in = (
            self._actor_edm2_emas[0],
            self._actor_edm2_emas[1],
        )
        # Release reference before donation inside eog_fn so XLA donates in-place!
        self._actor_edm2_emas = None
    ctx.draw_cv37_onpol_bundle = None
    ctx.has_cstar_stats = bool(ctx.cstar_nums and ctx.cstar_dens)
    ctx.actor_ema_beta_d = _put_one(np.float32(ctx.sched["actor_ema_beta"]), self._sharding)
    ctx.eval_ema_beta_d = (
        _put_one(
            np.float32(eval_ema_warmup_beta(float(ctx.rl_cfg.eval_ema_beta), self._eval_ema_steps)),
            self._sharding,
        )
        if ctx.update_eval_ema
        else None
    )
    ctx.eog_fn = self._get_end_of_gen_finalize_fn(
        actor_stepped=ctx.actor_stepped,
        update_eval_ema=ctx.update_eval_ema,
        update_actor_ema=ctx.update_actor_ema,
        pack_actor_ema=bool(ctx.sync_kl_ref and (not ctx.ref_reset_sync)),
        update_edm2_ema=ctx.update_edm2_ema,
    )
    (
        ctx.actor_ema,
        ctx.new_eval_ema,
        ctx.privq_ema,
        ctx.actor_ro_w,
        ctx.actor_s35,
        ctx.actor_ema_ro_w,
        ctx.actor_ema_s35,
        ctx.privq_ro_w,
        ctx.privq_s35,
        ctx.packed_scalars_d,
        ctx.new_edm2_0,
        ctx.new_edm2_1,
    ) = ctx.eog_fn(
        ctx.state.actor_ema,
        self._actor_eval_ema if ctx.update_eval_ema else None,
        ctx.actor_p,
        ctx.state.privq_ema,
        ctx.privq_p,
        ctx.eff_privq_ema_d,
        tuple(ctx.actor_gns),
        tuple(ctx.actor_gnas),
        tuple(ctx.actor_gnbs),
        tuple(ctx.actor_nfs),
        tuple(ctx.privq_gns),
        tuple(ctx.privq_gnas),
        tuple(ctx.privq_gnbs),
        tuple(ctx.privq_nfs),
        tuple(ctx.cstar_nums),
        tuple(ctx.cstar_dens),
        tuple(ctx.extra_leaves),
        self._init_dw1_d,
        self._init_dw2_d,
        ctx.edm2_ema_0_in,
        ctx.edm2_ema_1_in,
        ctx.edm2_b0_d,
        ctx.edm2_b1_d,
        ctx.actor_ema_beta_d,
        ctx.eval_ema_beta_d,
    )
    if ctx.update_edm2_ema:
        assert ctx.new_edm2_0 is not None and ctx.new_edm2_1 is not None
        self._actor_edm2_emas = [ctx.new_edm2_0, ctx.new_edm2_1]
    ctx.edm2_ema_0_in = None
    ctx.edm2_ema_1_in = None
    ctx.edm2_b0_d = None
    ctx.edm2_b1_d = None
    ctx.new_edm2_0 = None
    ctx.new_edm2_1 = None
    if ctx.rl_cfg.eval_ema_beta > 0.0:
        if self._actor_eval_ema is None:
            self.set_eval_actor(ctx.actor_ema, steps=0)
        elif ctx.update_eval_ema:
            self._actor_eval_ema = ctx.new_eval_ema
            self._eval_ema_steps += 1
