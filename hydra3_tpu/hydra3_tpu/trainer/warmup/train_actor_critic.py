from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from ...optim import generation_schedule
from ..packets import OpdTargetsAll
from .state import WarmupEnv


def _lower_train(
    self: Any,
    env: WarmupEnv,
    lowered_jobs: list[tuple[str, Any]],
) -> None:
    B_micro = env.B_micro
    _sds = env._sds
    a_opt_sds = env.a_opt_sds
    a_p_sds = env.a_p_sds
    can_skip_priv_wu = env.can_skip_priv_wu
    ch_all_sds = env.ch_all_sds
    crit_slab_sds = env.crit_slab_sds
    hero_all_sds = env.hero_all_sds
    n_crit_grp_mb = env.n_crit_grp_mb
    n_crit_grp_total = env.n_crit_grp_total
    n_grp_total = env.n_grp_total
    old_all_sds = env.old_all_sds
    pkts_all_sds = env.pkts_all_sds
    pkts_all_sds_nopriv = env.pkts_all_sds_nopriv
    q_opt_sds = env.q_opt_sds
    q_p_sds = env.q_p_sds
    rk_sds = env.rk_sds
    rl_cfg = env.rl_cfg
    s_bool = env.s_bool
    s_f32 = env.s_f32
    s_i32 = env.s_i32
    si_kw_actor = env.si_kw_actor
    tv_ring_sds = env.tv_ring_sds
    use_league = env.use_league

    use_actor_extra = bool(
        rl_cfg.adaptive_dr_cstar
        or (rl_cfg.adv_spread_filter_q > 0.0)
        or self._use_dynamic_clip
        or (rl_cfg.kuba_baseline and not rl_cfg.dr_control_variate)
        or self._has_opd
        or self._use_dynamic_kl_ema
        or self._use_dynamic_reading_w
        or self._use_dynamic_fwd_kl_scale
        or self._use_pion_warmup
        or self._use_v73_lr_mult
        or (self._actor_l2_init_wd > 0.0)
        or self._use_actor_qpub
        or self._use_actor_vh_priv
    )
    opd_targets_sds = (
        OpdTargetsAll(
            sigma_star=_sds((n_grp_total, B_micro, 32), jnp.float32),
            hard_mask=_sds((n_grp_total, B_micro), jnp.bool_),
            surp_w=_sds((n_grp_total, B_micro), jnp.float32),
            delta_jensen=_sds((n_grp_total, B_micro), jnp.float32),
            gamma_purif=_sds((n_grp_total, B_micro), jnp.float32),
        )
        if self._has_opd
        else None
    )
    if self._opd_mode == "1ply" and self._compute_opd_1ply_targets is not None:
        lowered_jobs.append(
            (
                "compute_opd_1ply_targets",
                self._compute_opd_1ply_targets.lower(
                    pkts_all_sds, old_all_sds, old_all_sds, old_all_sds, hero_all_sds
                ),
            )
        )
        if can_skip_priv_wu:
            lowered_jobs.append(
                (
                    "compute_opd_1ply_targets_nopriv",
                    self._compute_opd_1ply_targets.lower(
                        pkts_all_sds_nopriv, old_all_sds, old_all_sds, old_all_sds, hero_all_sds
                    ),
                )
            )
    actor_grad_extra_sds = (
        (
            _sds((4,), jnp.float32) if rl_cfg.adaptive_dr_cstar else None,
            s_f32 if rl_cfg.adv_spread_filter_q > 0.0 else None,
            s_f32 if self._use_dynamic_clip else None,
            s_f32 if self._use_dynamic_clip else None,
            s_bool if (rl_cfg.kuba_baseline and not rl_cfg.dr_control_variate) else None,
            _sds((n_grp_total, B_micro), jnp.float32) if rl_cfg.adaptive_dr_cstar else None,
            opd_targets_sds,
            s_f32 if self._use_dynamic_kl_ema else None,
            s_f32 if self._use_dynamic_reading_w else None,
            s_f32 if self._use_dynamic_fwd_kl_scale else None,
        )
        if use_actor_extra
        else ()
    )

    def _mk_opt_tail_sds(l2_sds: Any | None) -> tuple[Any, ...]:
        if l2_sds is not None:
            return (
                s_f32 if self._use_pion_warmup else None,
                s_bool if self._use_pion_warmup else None,
                s_f32 if self._use_v73_lr_mult else None,
                l2_sds,
            )
        if self._use_v73_lr_mult:
            return (
                s_f32 if self._use_pion_warmup else None,
                s_bool if self._use_pion_warmup else None,
                s_f32,
            )
        if self._use_pion_warmup:
            return (s_f32, s_bool)
        return ()

    actor_opt_tail_sds = _mk_opt_tail_sds(a_p_sds if self._actor_l2_init_wd > 0.0 else None)
    critic_opt_tail_sds = _mk_opt_tail_sds(q_p_sds if self._critic_l2_init_wd > 0.0 else None)
    actor_abc_tail_sds: tuple[Any, ...] = (
        (
            _sds((n_grp_total, B_micro, 32, 4), jnp.bfloat16) if self._use_actor_qpub else None,
            _sds((n_grp_total, B_micro, 4, 4), jnp.bfloat16) if self._use_actor_vh_priv else None,
            _sds((n_grp_total, B_micro, 21), jnp.bfloat16) if self._use_actor_vh_priv else None,
            s_bool,
        )
        if (self._use_actor_qpub or self._use_actor_vh_priv)
        else ()
    )
    if actor_abc_tail_sds:
        actor_opt_tail_pad = (
            actor_opt_tail_sds + (None,) * max(0, 4 - len(actor_opt_tail_sds)) + actor_abc_tail_sds
        )
        actor_extra_sds = actor_grad_extra_sds + actor_opt_tail_pad
    else:
        actor_extra_sds = actor_grad_extra_sds + actor_opt_tail_sds if use_actor_extra else ()
    if self._use_draw_cv37:
        dcv_sds = (
            _sds((n_crit_grp_total, B_micro), jnp.int8),
            _sds((n_crit_grp_total, B_micro, 37), jnp.uint8),
            _sds((n_crit_grp_total, B_micro), jnp.uint8),
            _sds((n_crit_grp_total, B_micro), jnp.bool_),
            _sds((n_crit_grp_total, B_micro, 4), jnp.float32),
            s_i32,
        )
        critic_opt_tail_sds = (
            critic_opt_tail_sds + (None,) * max(0, 4 - len(critic_opt_tail_sds)) + (dcv_sds,)
        )
    warm_sched1 = generation_schedule(max(1, int(rl_cfg.stage_start_gen) + 1), rl_cfg)
    warm_pion_act = bool(warm_sched1["pion_active"])
    warm_hb_act = bool(warm_sched1["hb_active"])
    warm_actor_mb_fn = self._get_actor_mb_step_fn(warm_pion_act, warm_hb_act)
    warm_actor_acc_fn = self._get_actor_apply_accum_opt_fn(warm_pion_act, warm_hb_act)
    warm_critic_mb_fn = self._get_critic_mb_step_fn(warm_pion_act, warm_hb_act)
    ks_lp_sds = _sds((n_grp_total, B_micro, 32), jnp.float32) if self._has_kickstart else None
    ks_warm_off = (not self._has_kickstart) or (int(rl_cfg.kickstart_decay_gens) < int(rl_cfg.gens))
    if self._has_kickstart:
        assert self._ks_teacher_full_fn is not None
        lowered_jobs.append(
            (
                "ks_teacher_full",
                self._ks_teacher_full_fn.lower(pkts_all_sds),
            )
        )
        if can_skip_priv_wu:
            lowered_jobs.append(
                (
                    "ks_teacher_full_nopriv",
                    self._ks_teacher_full_fn.lower(pkts_all_sds_nopriv),
                )
            )
        use_sp_ks_bucket = (not use_league) or (self._league_eff_opp_frac < 0.15)
        if use_sp_ks_bucket and self._ks_teacher_compact_sp_fn is not None:
            lowered_jobs.append(
                (
                    "ks_teacher_compact_sp",
                    self._ks_teacher_compact_sp_fn.lower(
                        pkts_all_sds,
                        _sds((self._ema_compact_groups_sp, B_micro), jnp.int32),
                        _sds((n_grp_total, B_micro), jnp.int32),
                    ),
                )
            )
            if can_skip_priv_wu:
                lowered_jobs.append(
                    (
                        "ks_teacher_compact_sp_nopriv",
                        self._ks_teacher_compact_sp_fn.lower(
                            pkts_all_sds_nopriv,
                            _sds((self._ema_compact_groups_sp, B_micro), jnp.int32),
                            _sds((n_grp_total, B_micro), jnp.int32),
                        ),
                    )
                )
        elif (not use_sp_ks_bucket) and self._ks_teacher_compact_fn is not None:
            lowered_jobs.append(
                (
                    "ks_teacher_compact",
                    self._ks_teacher_compact_fn.lower(
                        pkts_all_sds,
                        _sds((self._ema_compact_groups, B_micro), jnp.int32),
                        _sds((n_grp_total, B_micro), jnp.int32),
                    ),
                )
            )
            if can_skip_priv_wu:
                lowered_jobs.append(
                    (
                        "ks_teacher_compact_nopriv",
                        self._ks_teacher_compact_fn.lower(
                            pkts_all_sds_nopriv,
                            _sds((self._ema_compact_groups, B_micro), jnp.int32),
                            _sds((n_grp_total, B_micro), jnp.int32),
                        ),
                    )
                )
    if rl_cfg.actor_accum_gens > 1:
        actor_grad_args: tuple[Any, ...] = (
            (
                a_p_sds,
                pkts_all_sds,
                ch_all_sds,
                old_all_sds,
                old_all_sds,
                old_all_sds,
                hero_all_sds,
                _sds((n_grp_total, B_micro), jnp.float32),
                _sds((n_grp_total, B_micro, 4, 4), jnp.float32),
                _sds((n_grp_total, B_micro), jnp.float32),
                _sds((n_grp_total, B_micro), jnp.float32),
                _sds((self._actor_n_grp_mb,), jnp.int32),
                s_f32,
                s_f32,
                s_f32,
            )
            + actor_grad_extra_sds
            + actor_abc_tail_sds
        )
        actor_grad_args_nopriv = (
            (actor_grad_args[0], pkts_all_sds_nopriv) + actor_grad_args[2:]
            if can_skip_priv_wu
            else None
        )
        if self._has_kickstart:
            lowered_jobs.append(
                (
                    "actor_grad_only_ks",
                    self._actor_grad_only.lower(
                        *actor_grad_args,
                        ks_teacher_logp_all=ks_lp_sds,
                        ks_beta=s_f32,
                        **si_kw_actor,
                    ),
                )
            )
            if actor_grad_args_nopriv is not None:
                lowered_jobs.append(
                    (
                        "actor_grad_only_ks_nopriv",
                        self._actor_grad_only.lower(
                            *actor_grad_args_nopriv,
                            ks_teacher_logp_all=ks_lp_sds,
                            ks_beta=s_f32,
                            **si_kw_actor,
                        ),
                    )
                )
        if ks_warm_off:
            lowered_jobs.append(
                (
                    "actor_grad_only",
                    self._actor_grad_only.lower(*actor_grad_args, **si_kw_actor),
                )
            )
            if actor_grad_args_nopriv is not None:
                lowered_jobs.append(
                    (
                        "actor_grad_only_nopriv",
                        self._actor_grad_only.lower(*actor_grad_args_nopriv, **si_kw_actor),
                    )
                )
        accum_opt_args: tuple[Any, ...] = (
            a_p_sds,
            a_opt_sds,
            a_p_sds,
            s_f32,
            s_f32,
        ) + actor_opt_tail_sds
        lowered_jobs.append(
            (
                "actor_apply_accum_opt",
                warm_actor_acc_fn.lower(*accum_opt_args),
            )
        )
    else:
        actor_mb_args: tuple[Any, ...] = (
            a_p_sds,
            a_opt_sds,
            pkts_all_sds,
            ch_all_sds,
            old_all_sds,
            old_all_sds,
            old_all_sds,
            hero_all_sds,
            _sds((n_grp_total, B_micro), jnp.float32),
            _sds((n_grp_total, B_micro, 4, 4), jnp.float32),
            _sds((n_grp_total, B_micro), jnp.float32),
            _sds((n_grp_total, B_micro), jnp.float32),
            _sds((self._actor_n_grp_mb,), jnp.int32),
            s_f32,
            s_f32,
            s_f32,
            s_f32,
        ) + actor_extra_sds
        actor_mb_args_nopriv = (
            (actor_mb_args[:2] + (pkts_all_sds_nopriv,) + actor_mb_args[3:])
            if can_skip_priv_wu
            else None
        )
        if self._has_kickstart:
            lowered_jobs.append(
                (
                    "actor_mb_step_ks",
                    warm_actor_mb_fn.lower(
                        *actor_mb_args,
                        ks_teacher_logp_all=ks_lp_sds,
                        ks_beta=s_f32,
                        **si_kw_actor,
                    ),
                )
            )
            if actor_mb_args_nopriv is not None:
                lowered_jobs.append(
                    (
                        "actor_mb_step_ks_nopriv",
                        warm_actor_mb_fn.lower(
                            *actor_mb_args_nopriv,
                            ks_teacher_logp_all=ks_lp_sds,
                            ks_beta=s_f32,
                            **si_kw_actor,
                        ),
                    )
                )
        if ks_warm_off:
            lowered_jobs.append(
                (
                    "actor_mb_step",
                    warm_actor_mb_fn.lower(*actor_mb_args, **si_kw_actor),
                )
            )
            if actor_mb_args_nopriv is not None:
                lowered_jobs.append(
                    (
                        "actor_mb_step_nopriv",
                        warm_actor_mb_fn.lower(*actor_mb_args_nopriv, **si_kw_actor),
                    )
                )
    crit_mb_args: tuple[Any, ...] = (
        q_p_sds,
        q_opt_sds,
        crit_slab_sds,
        _sds((n_crit_grp_mb,), jnp.int32),
        s_f32,
        tv_ring_sds if self._use_unified_tv else None,
        s_i32,
        s_bool,
        rk_sds,
        s_i32,
        s_f32,
        q_p_sds if self._has_extra_grad_input else None,
        s_bool,
    ) + critic_opt_tail_sds
    if not self._can_skip_crit_slab_pure_tv:
        lowered_jobs.append(
            (
                "critic_mb_step",
                warm_critic_mb_fn.lower(*crit_mb_args),
            )
        )
    if self._can_skip_crit_slab_pure_tv:
        crit_mb_args_noslab = crit_mb_args[:2] + (None,) + crit_mb_args[3:]
        lowered_jobs.append(
            (
                "critic_mb_step_noslab",
                warm_critic_mb_fn.lower(*crit_mb_args_noslab),
            )
        )
