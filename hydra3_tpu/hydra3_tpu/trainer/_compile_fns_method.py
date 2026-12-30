"""Compile all trainer JIT closures and apply them to the trainer."""

from __future__ import annotations

from .compile.actor_accum import build_actor_accum
from .compile.actor_builder import build_actor_builder
from .compile.actor_opd_buf import build_actor_opd_buf
from .compile.compiled_fns import CompiledFns, CompileInputs
from .compile.critic_mb import build_critic_mb
from .compile.critic_setup import build_critic_setup
from .compile.fork_eval import build_fork_eval
from .compile.fork_grads import build_fork_grads
from .compile.misc_jits import build_ema_fn
from .compile.opd_ks import build_opd_ks
from .compile.rollout_pack import build_rollout_pack
from .compile.rollout_si import build_rollout_si
from .compile.rollout_steps import build_rollout_steps
from .compile.scale_ds4 import build_scale_ds4
from .compile.setup import build_setup
from .compile.sweep_builder import build_sweep_family
from .compile.sweep_config import build_sweep_config
from .compile.sweep_variants import build_sweep_variants
from .compile.vr2_imag import build_vr2_imag


class _CompileFnsMethodMixin:
    def _compile_fns(self) -> None:
        inputs = CompileInputs(
            actor_cfg=self.actor_cfg,
            privq_cfg=self.privq_cfg,
            rl_cfg=self.rl_cfg,
            u4=self.u4,
            kernel_ops=self.kernel_ops,
            rollout_kernel_ops=self.rollout_kernel_ops,
            pack_steps=self.pack_steps,
            _actor_l2_init_wd=self._actor_l2_init_wd,
            _can_compact_crit_78=self._can_compact_crit_78,
            _can_compact_ema=self._can_compact_ema,
            _core_muon_lr_mult=self._core_muon_lr_mult,
            _crit_n_grp_total=self._crit_n_grp_total,
            _critic_l2_init_wd=self._critic_l2_init_wd,
            _ema_compact_groups=self._ema_compact_groups,
            _ema_compact_groups_sp=self._ema_compact_groups_sp,
            _has_fork_feature=self._has_fork_feature,
            _has_kickstart=self._has_kickstart,
            _has_opd=self._has_opd,
            _has_opd_buffer=self._has_opd_buffer,
            _has_tok_ext=self._has_tok_ext,
            _has_tv_feature=self._has_tv_feature,
            _kickstart_temp=self._kickstart_temp,
            _ks_scorer_weights=self._ks_scorer_weights,
            _ks_teacher_cfg=self._ks_teacher_cfg,
            _ks_teacher_params=self._ks_teacher_params,
            _ks_use_pallas=self._ks_use_pallas,
            _ks_vmem_weights=self._ks_vmem_weights,
            _league_eff_opp_frac=self._league_eff_opp_frac,
            _loop_kd_weight=self._loop_kd_weight,
            _max_events=self._max_events,
            _mu_k=self._mu_k,
            _mu_u4_table_d=self._mu_u4_table_d,
            _opd_mode=self._opd_mode,
            _packed_tok_pub=self._packed_tok_pub,
            _q_beh_commit_floor=self._q_beh_commit_floor,
            _sharding=self._sharding,
            _si_cfg=self._si_cfg,
            _skip_belief_targets=self._skip_belief_targets,
            _static_league_opp_weights=self._static_league_opp_weights,
            _tv_bs=self._tv_bs,
            _tv_min_fill=self._tv_min_fill,
            _tv_ring=self._tv_ring,
            _use_actor_qpub=self._use_actor_qpub,
            _use_actor_vh_priv=self._use_actor_vh_priv,
            _use_draw_cv37=self._use_draw_cv37,
            _use_imag_deal=self._use_imag_deal,
            _use_multi_utility=self._use_multi_utility,
            _use_privq_tql=self._use_privq_tql,
            _use_q_beh=self._use_q_beh,
            _use_qboost_4seat=self._use_qboost_4seat,
            _use_reading_target=self._use_reading_target,
            _use_single_interv=self._use_single_interv,
            _use_vr2=self._use_vr2,
            _use_vr2_by_profile=self._use_vr2_by_profile,
            _use_vr3_aux=self._use_vr3_aux,
            _use_vr3_opp_cv4=self._use_vr3_opp_cv4,
            _use_vr3_otb=self._use_vr3_otb,
        )
        setup = build_setup(inputs)
        rollout_pack = build_rollout_pack(
            B_hero=setup.B_hero,
            B_micro=setup.B_micro,
            max_ev=setup.max_ev,
            n_grp_total=setup.n_grp_total,
            pack_out_s=setup.pack_out_s,
            skip_belief_targets=setup.skip_belief_targets,
        )
        rollout_steps = build_rollout_steps(
            inputs,
            B_hero=setup.B_hero,
            B_opp=setup.B_opp,
            Bc=setup.Bc,
            actor_cfg=setup.actor_cfg,
            rkops=setup.rkops,
            use_compact_league=setup.use_compact_league,
            flat_league_total_rows=setup.flat_league_total_rows,
        )
        rollout_si = build_rollout_si(
            B_hero=setup.B_hero,
            Bc=setup.Bc,
            actor_cfg=setup.actor_cfg,
            rkops=setup.rkops,
            si_cfg_jit=rollout_steps.si_cfg_jit,
            skip_q_pub_kw=rollout_steps.skip_q_pub_kw,
            use_single_interv=rollout_steps.use_single_interv,
        )
        sweep_config = build_sweep_config(
            inputs,
            crit_slab_out_s=setup.crit_slab_out_s,
            rl_cfg=setup.rl_cfg,
            use_single_interv=rollout_steps.use_single_interv,
        )
        sweep_family = build_sweep_family(
            B_micro=setup.B_micro,
            Bc=setup.Bc,
            actor_cfg=setup.actor_cfg,
            can_compact_crit_78=setup.can_compact_crit_78,
            can_run_draw_cv37=sweep_config.can_run_draw_cv37,
            draw_cv37_fwd_fn=sweep_config.draw_cv37_fwd_fn,
            extract_sc_mid_fn=sweep_config.extract_sc_mid_fn,
            max_ev=setup.max_ev,
            mu_u4_tbl=sweep_config.mu_u4_tbl,
            n_crit_grp_total=setup.n_crit_grp_total,
            n_grp_total=setup.n_grp_total,
            n_steps=setup.n_steps,
            need_v_state_out=sweep_config.need_v_state_out,
            privq_cfg=setup.privq_cfg,
            pure_v_sweep=sweep_config.pure_v_sweep,
            q_beh_floor=rollout_steps.q_beh_floor,
            rkops=setup.rkops,
            rl_cfg=setup.rl_cfg,
            run_crn_in_sweep=sweep_config.run_crn_in_sweep,
            skip_q_pub_kw=rollout_steps.skip_q_pub_kw,
            sweep_out_s=sweep_config.sweep_out_s,
            u4=setup.u4,
            use_actor_qpub=sweep_config.use_actor_qpub,
            use_actor_vh_priv=sweep_config.use_actor_vh_priv,
            use_mu=sweep_config.use_mu,
            use_q_beh=rollout_steps.use_q_beh,
            use_qb4=sweep_config.use_qb4,
            use_single_interv=rollout_steps.use_single_interv,
            use_vr3_opp_cv4=sweep_config.use_vr3_opp_cv4,
            use_vr3_otb=sweep_config.use_vr3_otb,
        )
        sweep_variants = build_sweep_variants(
            inputs,
            _make_sweep_and_gae_fn=sweep_family._make_sweep_and_gae_fn,
        )

        if setup.rl_cfg.actor_anchor_wd > 0.0:
            raise ValueError(
                f"actor_anchor_wd={setup.rl_cfg.actor_anchor_wd} is unsupported on TPU "
                "(no proximal BC anchor subtraction yet, and ignored under Muon/Pion); "
                "set actor_anchor_wd=0.0 and use region_b_wd / --adam-wd instead."
            )
        eff_actor_rb_wd = float(setup.rl_cfg.region_b_wd)
        actor_accum = build_actor_accum(
            inputs,
            B_micro=setup.B_micro,
            _stack_bb=setup._stack_bb,
            _unstack_bb=setup._unstack_bb,
            actor_bb_keys=setup.actor_bb_keys,
            actor_cfg=setup.actor_cfg,
            bb_vert_op=setup.bb_vert_op,
            can_hoist_actor_bb=setup.can_hoist_actor_bb,
            kops=setup.kops,
            n_grp_mb=setup.n_grp_mb,
            n_grp_total=setup.n_grp_total,
            q_beh_floor=rollout_steps.q_beh_floor,
            rl_cfg=setup.rl_cfg,
            skip_belief_targets=setup.skip_belief_targets,
            use_q_beh=rollout_steps.use_q_beh,
        )
        actor_builder = build_actor_builder(
            inputs,
            _actor_accum_grads_impl=actor_accum._actor_accum_grads_impl,
            actor_cfg=setup.actor_cfg,
            eff_actor_rb_wd=eff_actor_rb_wd,
            rl_cfg=setup.rl_cfg,
        )
        actor_opd_buf = build_actor_opd_buf(
            inputs,
            actor_cfg=setup.actor_cfg,
            actor_opt_extra_kw=actor_builder.actor_opt_extra_kw,
            kops=setup.kops,
            rl_cfg=setup.rl_cfg,
        )
        critic_setup = build_critic_setup(
            inputs,
            B_micro=setup.B_micro,
            can_hoist_privq_bb=setup.can_hoist_privq_bb,
            rl_cfg=setup.rl_cfg,
        )
        critic_mb = build_critic_mb(
            B_micro=setup.B_micro,
            _stack_bb=setup._stack_bb,
            _unstack_bb=setup._unstack_bb,
            actor_opt_extra_kw=actor_builder.actor_opt_extra_kw,
            b_sub_tv=critic_setup.b_sub_tv,
            bb_vert_op=setup.bb_vert_op,
            can_hoist_crit_eff=critic_setup.can_hoist_crit_eff,
            can_run_draw_cv37=sweep_config.can_run_draw_cv37,
            critic_l2_init_wd=actor_builder.critic_l2_init_wd,
            draw_cv37_loss_fn=sweep_config.draw_cv37_loss_fn,
            has_extra_grad_input=critic_setup.has_extra_grad_input,
            kops=setup.kops,
            max_ev=setup.max_ev,
            n_sub_tv=critic_setup.n_sub_tv,
            privq_bb_keys=setup.privq_bb_keys,
            privq_cfg=setup.privq_cfg,
            rl_cfg=setup.rl_cfg,
            tql_idx_np=critic_setup.tql_idx_np,
            u4=setup.u4,
            use_contig_tv=critic_setup.use_contig_tv,
            use_privq_tql=critic_setup.use_privq_tql,
            use_s3_privq_replay=critic_setup.use_s3_privq_replay,
            use_unified_tv=critic_setup.use_unified_tv,
        )
        fork_grads = build_fork_grads(
            b_sub_sep=critic_setup.b_sub_sep,
            kops=setup.kops,
            max_tv_passes=critic_setup.max_tv_passes,
            n_sub_sep=critic_setup.n_sub_sep,
            privq_cfg=setup.privq_cfg,
            rl_cfg=setup.rl_cfg,
            tv_bs=critic_setup.tv_bs,
            u4=setup.u4,
            use_contig_tv_sep=critic_setup.use_contig_tv_sep,
            use_s3_privq_replay=critic_setup.use_s3_privq_replay,
        )
        fork_eval = build_fork_eval(
            B_micro=setup.B_micro,
            actor_cfg=setup.actor_cfg,
            n_grp_total=setup.n_grp_total,
            privq_cfg=setup.privq_cfg,
            rkops=setup.rkops,
            rl_cfg=setup.rl_cfg,
            u4=setup.u4,
        )
        vr2_imag = build_vr2_imag(
            inputs,
            B_micro=setup.B_micro,
            Bc=setup.Bc,
            n_grp_total=setup.n_grp_total,
            privq_cfg=setup.privq_cfg,
            rkops=setup.rkops,
            rl_cfg=setup.rl_cfg,
            u4=setup.u4,
            use_vr3_otb=sweep_config.use_vr3_otb,
        )
        scale_ds4 = build_scale_ds4()
        opd_ks = build_opd_ks(
            inputs,
            B_micro=setup.B_micro,
            actor_cfg=setup.actor_cfg,
            n_grp_total=setup.n_grp_total,
            rl_cfg=setup.rl_cfg,
        )
        ema = build_ema_fn()

        compiled = CompiledFns(
            _actor_apply_accum_opt=actor_builder.actor_apply_accum_opt_fn,
            _actor_grad_add=actor_builder.actor_grad_add_fn,
            _actor_grad_only=actor_builder.actor_grad_only_fn,
            _actor_mb_step=actor_builder.actor_mb_step_fn,
            _actor_opd_buf_step=actor_opd_buf.actor_opd_buf_step,
            _b_hero=setup.B_hero,
            _b_hero_3=setup.b_hero_3,
            _b_opp=setup.B_opp,
            _b_opp_3=setup.b_opp_3,
            _b_opp_3_caps=setup.b_opp_3_caps,
            _b_strag=setup.b_strag,
            _can_hoist_actor_bb=setup.can_hoist_actor_bb,
            _can_hoist_privq_bb=setup.can_hoist_privq_bb,
            _can_pack_a=setup.can_pack_a,
            _can_pack_q=setup.can_pack_q,
            _compute_opd_1ply_targets=opd_ks.compute_opd_1ply_targets,
            _critic_mb_step=critic_mb.critic_mb_step_fn,
            _desc_i8_fmt=setup.desc_i8_fmt,
            _diag_weight_canaries=fork_eval.diag_weight_canaries_fn,
            _ema_fn=ema.ema_fn,
            _flat_league_total_rows=setup.flat_league_total_rows,
            _fork_actor_step=fork_eval.fork_actor_step_fn,
            _fork_boot_val=fork_eval.fork_boot_val_fn,
            _fork_grad_fn=fork_grads.fork_grad_fn,
            _fork_privq_root=fork_eval.fork_privq_root_fn,
            _gather_asi_cand=fork_eval.gather_asi_cand_fn,
            _gather_boot_lp=fork_eval.gather_boot_lp_fn,
            _has_extra_grad_input=critic_setup.has_extra_grad_input,
            _imag_ch20_scatter_add=vr2_imag.imag_ch20_scatter_add_fn,
            _imag_ch20_std=vr2_imag.imag_ch20_std_fn,
            _imag_deal_val_chunk=vr2_imag.imag_deal_val_chunk_fn,
            _inv_ngrp=setup.inv_ngrp,
            _ks_teacher_compact_fn=opd_ks.ks_teacher_compact_fn,
            _ks_teacher_compact_sp_fn=opd_ks.ks_teacher_compact_sp_fn,
            _ks_teacher_full_fn=opd_ks.ks_teacher_full_fn,
            _make_actor_apply_accum_opt_phase=actor_builder.make_actor_apply_accum_opt_phase,
            _make_actor_mb_step_phase=actor_builder.make_actor_mb_step_phase,
            _make_actor_opd_buf_step_phase=actor_opd_buf.make_actor_opd_buf_step_phase,
            _make_critic_mb_step_phase=critic_mb.make_critic_mb_step_phase,
            _make_sweep_and_gae_fn=sweep_family._make_sweep_and_gae_fn,
            _mega=setup.mega,
            _ovf_merge_slot=rollout_steps.ovf_merge_slot_fn,
            _ovf_pad_lp=rollout_steps.ovf_pad_lp_fn,
            _pack_actor_infer=setup.pack_actor_infer,
            _pack_actor_ro=setup.pack_actor_ro,
            _pack_out_s=setup.pack_out_s,
            _pack_out_s_nopriv=setup.pack_out_s_nopriv,
            _pack_out_s_packed=setup.pack_out_s_packed,
            _pack_out_s_packed_nopriv=setup.pack_out_s_packed_nopriv,
            _pack_privq_boot_infer=setup.pack_privq_boot_infer,
            _pack_privq_infer=setup.pack_privq_infer,
            _pack_privq_ro=setup.pack_privq_ro,
            _pack_s35=setup.pack_s35,
            _part_to_raw_step=rollout_pack.part_to_raw_step_fn,
            _pkts_all_out_s=setup.pkts_all_out_s,
            _pkts_all_packed_out_s=setup.pkts_all_packed_out_s,
            _pure_v_sweep=sweep_config.pure_v_sweep,
            _rollout_step_league=rollout_steps.rollout_step_league_legacy_fn,
            _rollout_step_league_full_w8=rollout_steps.rollout_step_league_full_w8_fn,
            _rollout_step_league_full_w8_si=rollout_si.rollout_step_league_full_w8_si_fn,
            _rollout_step_league_part_compact=(rollout_steps.rollout_step_league_part_compact_fn),
            _rollout_step_league_part_compact_si=(
                rollout_si.rollout_step_league_part_compact_si_fn
            ),
            _rollout_step_w8=rollout_steps.rollout_step_w8_fn,
            _rollout_step_w8_si=rollout_si.rollout_step_w8_si_fn,
            _scale_ds4_pts=scale_ds4.scale_ds4_pts,
            _skip_q_pub_kw=rollout_steps.skip_q_pub_kw,
            _stack_and_pack_part_rollout=rollout_pack.stack_and_pack_part_rollout_fn,
            _stack_and_pack_raw_groups=rollout_pack.stack_and_pack_raw_groups_fn,
            _stack_and_pack_raw_groups_both_lp=(rollout_pack.stack_and_pack_raw_groups_both_lp_fn),
            _stack_and_pack_raw_rollout=rollout_pack.stack_and_pack_raw_rollout_fn,
            _sweep_and_gae=sweep_variants.sweep_and_gae_full_fn,
            _sweep_and_gae_compact=sweep_variants.sweep_and_gae_compact_fn,
            _sweep_and_gae_ema_compact=sweep_variants.sweep_and_gae_ema_compact_fn,
            _sweep_and_gae_ema_compact_sp=sweep_variants.sweep_and_gae_ema_compact_sp_fn,
            _sweep_and_gae_full=sweep_variants.sweep_and_gae_full_fn,
            _sweep_and_gae_no_ema=sweep_variants.sweep_and_gae_no_ema_fn,
            _sweep_b_act=setup.sweep_b_act,
            _sweep_noslab_cache={},
            _tok_row4_fmt=setup.tok_row4_fmt,
            _tv_b_sub=critic_setup.tv_b_sub,
            _tv_separate_grad_fn=fork_grads.tv_separate_grad_fn,
            _tv_unif_eval=fork_eval.tv_unif_eval_fn,
            _tv_unif_eval_append=fork_eval.tv_unif_eval_append_fn,
            _u32_3d_fmt=setup.u32_3d_fmt,
            _use_compact_ema=setup.use_compact_ema,
            _use_contig_tv=critic_setup.use_contig_tv,
            _use_separate_tv=critic_setup.use_separate_tv,
            _use_unified_tv=critic_setup.use_unified_tv,
            _vr2_apply_and_gram=vr2_imag.vr2_apply_and_gram_fn,
        )
        compiled.apply_to(self)
