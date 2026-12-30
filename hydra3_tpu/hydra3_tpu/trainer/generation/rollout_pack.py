from __future__ import annotations

import numpy as np

from ..league_metrics_helpers import _put_tuple
from ..packets import StepOutcome
from ..raw_unpack_k import _build_batched_vgrp_rp, _build_ema_compact_indices
from .state import GenerationState


def pack_rollout_groups(self, ctx: GenerationState) -> None:
    if ctx.use_host_staged_groups and ctx.use_flat_rollout_league:
        assert ctx.ch_all_host is not None and ctx.comb_all_host is not None
        if ctx.use_chunked_old_lp:
            assert ctx.pack_flat_fn is not None
            ctx.ch_all_d, ctx.hero_all_d = _put_tuple(
                (
                    ctx.ch_all_host.reshape(ctx.n_grp_total, ctx.B_micro),
                    ctx.hero_all_host.reshape(ctx.n_grp_total, ctx.B_micro),
                ),
                self._sharding,
                is_cpu=ctx.is_cpu_dev,
            )
            ctx.flat_old_chunks = tuple(x for c in range(ctx.C) for x in ctx.old_lp_chunks_c[c])
            if ctx.can_split_raw_k:
                ctx.flat_bf16_grps = tuple(
                    g for c in range(ctx.C) for g in ctx.raw_groups_bf16_c[c]
                )
                ctx.flat_tail_grps = tuple(
                    g for c in range(ctx.C) for g in ctx.raw_groups_tail_c[c]
                )
                ctx.pkts_all, ctx.ch_local_all, ctx.old_all, ctx.hero_all = ctx.pack_flat_fn(
                    ctx.flat_bf16_grps,
                    ctx.flat_tail_grps,
                    ctx.ch_all_d,
                    ctx.flat_old_chunks,
                    ctx.hero_all_d,
                )
                ctx.raw_groups_bf16_c = None
                ctx.raw_groups_tail_c = None
                ctx.flat_bf16_grps = None
                ctx.flat_tail_grps = None
            else:
                ctx.flat_raw_grps = tuple(g for c in range(ctx.C) for g in ctx.raw_groups_flat_c[c])
                ctx.pkts_all, ctx.ch_local_all, ctx.old_all, ctx.hero_all = ctx.pack_flat_fn(
                    ctx.flat_raw_grps, ctx.ch_all_d, ctx.flat_old_chunks, ctx.hero_all_d
                )
                ctx.raw_groups_flat_c = None
                ctx.flat_raw_grps = None
            ctx.ch_all_d = None
            ctx.hero_all_d = None
            ctx.flat_old_chunks = None
            ctx.old_lp_chunks_c.clear()
            ctx.both_lp_c.clear()
        else:
            ctx.ch_all_d, ctx.hero_all_d, ctx.comb_all_d = _put_tuple(
                (
                    ctx.ch_all_host.reshape(ctx.n_grp_total, ctx.B_micro),
                    ctx.hero_all_host.reshape(ctx.n_grp_total, ctx.B_micro),
                    ctx.comb_all_host.reshape(ctx.N_steps, ctx.Bc),
                ),
                self._sharding,
                is_cpu=ctx.is_cpu_dev,
            )
            ctx.flat_both_lp = tuple(x for c in range(ctx.C) for x in ctx.both_lp_c[c])
            if ctx.use_flat_raw_k:
                assert ctx.pack_flat_fn is not None
                if ctx.can_split_raw_k:
                    ctx.flat_bf16_grps = tuple(
                        g for c in range(ctx.C) for g in ctx.raw_groups_bf16_c[c]
                    )
                    ctx.flat_tail_grps = tuple(
                        g for c in range(ctx.C) for g in ctx.raw_groups_tail_c[c]
                    )
                    ctx.pkts_all, ctx.ch_local_all, ctx.old_all, ctx.hero_all = ctx.pack_flat_fn(
                        ctx.flat_bf16_grps,
                        ctx.flat_tail_grps,
                        ctx.ch_all_d,
                        ctx.flat_both_lp,
                        ctx.comb_all_d,
                        ctx.hero_all_d,
                    )
                    ctx.raw_groups_bf16_c = None
                    ctx.raw_groups_tail_c = None
                    ctx.flat_bf16_grps = None
                    ctx.flat_tail_grps = None
                else:
                    ctx.flat_raw_grps = tuple(
                        g for c in range(ctx.C) for g in ctx.raw_groups_flat_c[c]
                    )
                    ctx.pkts_all, ctx.ch_local_all, ctx.old_all, ctx.hero_all = ctx.pack_flat_fn(
                        ctx.flat_raw_grps,
                        ctx.ch_all_d,
                        ctx.flat_both_lp,
                        ctx.comb_all_d,
                        ctx.hero_all_d,
                    )
                    ctx.raw_groups_flat_c = None
                    ctx.flat_raw_grps = None
            else:
                ctx.flat_groups = tuple(g for c in range(ctx.C) for g in ctx.raw_groups_c[c])
                ctx.pkts_all, ctx.ch_local_all, ctx.old_all, ctx.hero_all = (
                    self._stack_and_pack_raw_groups_both_lp(
                        ctx.flat_groups,
                        ctx.ch_all_d,
                        ctx.flat_both_lp,
                        ctx.comb_all_d,
                        ctx.hero_all_d,
                    )
                )
                ctx.raw_groups_c = None
                ctx.flat_groups = None
            ctx.ch_all_d = None
            ctx.hero_all_d = None
            ctx.comb_all_d = None
            ctx.flat_both_lp = None
            ctx.both_lp_c.clear()
    elif ctx.use_host_staged_groups:
        ctx.flat_ch = tuple(x for c in range(ctx.C) for x in ctx.ch_local_c[c])
        ctx.flat_old = tuple(x for c in range(ctx.C) for x in ctx.old_lp_c[c])
        ctx.flat_hero = tuple(x for c in range(ctx.C) for x in ctx.hero_c[c])
        if ctx.use_flat_raw_k:
            assert ctx.pack_flat_fn is not None
            if ctx.can_split_raw_k:
                ctx.flat_bf16_grps = tuple(
                    g for c in range(ctx.C) for g in ctx.raw_groups_bf16_c[c]
                )
                ctx.flat_tail_grps = tuple(
                    g for c in range(ctx.C) for g in ctx.raw_groups_tail_c[c]
                )
                ctx.pkts_all, ctx.ch_local_all, ctx.old_all, ctx.hero_all = ctx.pack_flat_fn(
                    ctx.flat_bf16_grps,
                    ctx.flat_tail_grps,
                    ctx.flat_ch,
                    ctx.flat_old,
                    ctx.flat_hero,
                )
                ctx.raw_groups_bf16_c = None
                ctx.raw_groups_tail_c = None
                ctx.flat_bf16_grps = None
                ctx.flat_tail_grps = None
            else:
                ctx.flat_raw_grps = tuple(g for c in range(ctx.C) for g in ctx.raw_groups_flat_c[c])
                ctx.pkts_all, ctx.ch_local_all, ctx.old_all, ctx.hero_all = ctx.pack_flat_fn(
                    ctx.flat_raw_grps, ctx.flat_ch, ctx.flat_old, ctx.flat_hero
                )
                ctx.raw_groups_flat_c = None
                ctx.flat_raw_grps = None
        else:
            ctx.flat_groups = tuple(g for c in range(ctx.C) for g in ctx.raw_groups_c[c])
            ctx.pkts_all, ctx.ch_local_all, ctx.old_all, ctx.hero_all = (
                self._stack_and_pack_raw_groups(
                    ctx.flat_groups, ctx.flat_ch, ctx.flat_old, ctx.flat_hero
                )
            )
            ctx.raw_groups_c = None
            ctx.flat_groups = None
        ctx.flat_ch = None
        ctx.flat_old = None
        ctx.flat_hero = None
    elif ctx.use_donated_raw1_ring:
        ctx.pkts_all = ctx.ring_state[0]
        ctx.ch_local_all = ctx.ring_state[1]
        ctx.old_all = ctx.ring_state[2]
        ctx.ring_state[0] = ctx.ring_state[1] = ctx.ring_state[2] = None
        if ctx.skip_priv_extra and (ctx.pkts_all.priv_extra_bf16 is not None):
            ctx.pkts_all = ctx.pkts_all._replace(priv_extra_bf16=None)
        ctx.hero_all = self._ones_ngrp_bmicro_bool_d
        ctx.raw1_bf16_c.clear()
        ctx.raw1_tail_c.clear()
    elif ctx.use_flat_rollout_selfplay:
        assert ctx.pack_selfplay_raw1_fn is not None
        ctx.flat_bf16_steps = tuple(x for c in range(ctx.C) for x in ctx.raw1_bf16_c[c])
        ctx.flat_tail_steps = tuple(x for c in range(ctx.C) for x in ctx.raw1_tail_c[c])
        ctx.flat_ch = tuple(x for c in range(ctx.C) for x in ctx.ch_local_c[c])
        ctx.flat_old = tuple(x for c in range(ctx.C) for x in ctx.old_lp_c[c])
        ctx.pkts_all, ctx.ch_local_all, ctx.old_all, ctx.hero_all = ctx.pack_selfplay_raw1_fn(
            ctx.flat_bf16_steps, ctx.flat_tail_steps, ctx.flat_ch, ctx.flat_old
        )
        ctx.flat_bf16_steps = None
        ctx.flat_tail_steps = None
        ctx.flat_ch = None
        ctx.flat_old = None
        ctx.raw1_bf16_c.clear()
        ctx.raw1_tail_c.clear()
    else:
        ctx.flat_ch = tuple(x for c in range(ctx.C) for x in ctx.ch_local_c[c])
        ctx.flat_old = tuple(x for c in range(ctx.C) for x in ctx.old_lp_c[c])
        ctx.flat_hero = tuple(x for c in range(ctx.C) for x in ctx.hero_c[c])
        ctx.flat_pkts_list = [p for c in range(ctx.C) for p in ctx.pkts_c[c]]
        ctx.flat_kinds = [k for c in range(ctx.C) for k in ctx.pkt_kinds_c[c]]
        if all(k == "part" for k in ctx.flat_kinds):
            ctx.pkts_all, ctx.ch_local_all, ctx.old_all, ctx.hero_all = (
                self._stack_and_pack_part_rollout(
                    tuple(ctx.flat_pkts_list), ctx.flat_ch, ctx.flat_old, ctx.flat_hero
                )
            )
        else:
            ctx.raw_flat = tuple(
                self._part_to_raw_step(p) if k == "part" else p
                for p, k in zip(ctx.flat_pkts_list, ctx.flat_kinds)
            )
            ctx.pkts_all, ctx.ch_local_all, ctx.old_all, ctx.hero_all = (
                self._stack_and_pack_raw_rollout(
                    ctx.raw_flat, ctx.flat_ch, ctx.flat_old, ctx.flat_hero
                )
            )
        ctx.flat_pkts_list = None
        ctx.flat_kinds = None
        ctx.flat_ch = None
        ctx.flat_old = None
        ctx.flat_hero = None
    for _omp_loop_39 in (
        ctx.pkts_c,
        ctx.pkt_kinds_c,
        ctx.ch_local_c,
        ctx.old_lp_c,
        ctx.hero_c,
    ):
        ctx._lst = _omp_loop_39
        ctx._lst.clear()
    ctx.do_kickstart = bool(
        self._has_kickstart
        and (not ctx.sched["critic_only"])
        and (float(ctx.sched["kickstart_beta"]) > 0.0)
    )
    ctx.use_sp_ema_bucket = (not ctx.use_league) or (self._league_eff_opp_frac < 0.15)
    ctx.ema_target_groups = (
        self._ema_compact_groups_sp
        if ctx.use_sp_ema_bucket
        else (self._ema_compact_groups if self._can_compact_ema else 0)
    )
    ctx.ema_target_fn = (
        self._sweep_and_gae_ema_compact_sp
        if ctx.use_sp_ema_bucket
        else self._sweep_and_gae_ema_compact
    )
    ctx.ks_target_fn = (
        self._ks_teacher_compact_sp_fn if ctx.use_sp_ema_bucket else self._ks_teacher_compact_fn
    )
    ctx.need_compact_idx = bool(
        (
            ctx.need_actor_ema
            and (
                ((not ctx.can_pipeline_sweeps) and (ctx.ema_target_fn is not None))
                or ctx.defer_pipe_actor_ema
            )
        )
        or (ctx.do_kickstart and (ctx.ks_target_fn is not None))
    )
    ctx.ema_compact_pair = None
    if ctx.need_compact_idx and (ctx.ema_target_groups > 0):
        ctx.ema_compact_pair = _build_ema_compact_indices(
            ctx.lc_all_host,
            ctx.hero_all_host,
            ctx.n_grp_total,
            ctx.ema_target_groups,
            ctx.B_micro,
        )
    ctx.out_host_parts = [
        ctx.outs_td.reshape(ctx.N_steps, ctx.Bc),
        ctx.outs_kd.reshape(ctx.N_steps, ctx.Bc),
        ctx.outs_rk4.reshape(ctx.N_steps, ctx.Bc, 4),
        ctx.outs_ds4.reshape(ctx.N_steps, ctx.Bc, 4),
    ]
    if ctx.use_crn_key:
        assert ctx.crn_key_all_host is not None
        ctx.out_host_parts.append(ctx.crn_key_all_host.reshape(ctx.N_steps, ctx.Bc))
        ctx.out_host_parts.append(np.float32(self._crn_loo_beta_lag))
    if ctx.use_vgrp:
        assert self._vgrp_oracle is not None
        ctx.out_host_parts.append(
            _build_batched_vgrp_rp(
                self._vgrp_oracle,
                ctx.vgrp_req_c,
                ctx.C,
                ctx.T,
                ctx.Bc,
                min_round=ctx.rl_cfg.vgrp_min_round,
            )
        )
    if ctx.outs_open_win4 is not None:
        ctx.out_host_parts.append(ctx.outs_open_win4.reshape(ctx.N_steps, ctx.Bc, 4))
    if ctx.outs_dama_win4 is not None:
        ctx.out_host_parts.append(ctx.outs_dama_win4.reshape(ctx.N_steps, ctx.Bc, 4))
    if ctx.outs_riichi_decl4 is not None:
        ctx.out_host_parts.append(ctx.outs_riichi_decl4.reshape(ctx.N_steps, ctx.Bc, 4))
    ctx.opp_cv_scale_cur = (
        0.0
        if (ctx.sched["critic_only"] or self._use_vr3_opp_cv4)
        else min(float(ctx.sched["alpha_q"]), float(self._cstar_opp))
    )
    if self._use_decoupled_gae_inter:
        ctx.out_host_parts.append(np.float32(ctx.sched["gae_lam_inter"]))
    if self._use_qboost_4seat:
        ctx.out_host_parts.append(np.float32(ctx.opp_cv_scale_cur))
    if self._use_multi_utility:
        assert ctx.prof_seat_all_host is not None and ctx.boot_prof_seat_host is not None
        ctx.out_host_parts.append(ctx.prof_seat_all_host.reshape(ctx.N_steps, ctx.Bc, 4))
        ctx.out_host_parts.append(ctx.boot_prof_seat_host)
    if ctx.has_draw_cv37_views:
        assert (
            ctx.draw_obs_host is not None
            and ctx.draw_u37_host is not None
            and ctx.draw_is_new_host is not None
            and ctx.draw_seat_host is not None
        )
        ctx.out_host_parts.append(ctx.draw_obs_host.reshape(ctx.N_steps, ctx.Bc))
        ctx.out_host_parts.append(ctx.draw_u37_host.reshape(ctx.N_steps, ctx.Bc, 37))
        ctx.out_host_parts.append(ctx.draw_is_new_host.reshape(ctx.N_steps, ctx.Bc))
        ctx.out_host_parts.append(ctx.draw_seat_host.reshape(ctx.N_steps, ctx.Bc))
    if ctx.ema_compact_pair is not None:
        ctx.out_host_parts.append(ctx.ema_compact_pair[0])
        ctx.out_host_parts.append(ctx.ema_compact_pair[1])
    ctx.out_dev = _put_tuple(tuple(ctx.out_host_parts), self._sharding)
    ctx.od_idx = 4
    ctx.crn_key_d = ctx.out_dev[ctx.od_idx] if ctx.use_crn_key else None
    ctx.crn_beta_lag_d = ctx.out_dev[ctx.od_idx + 1] if ctx.use_crn_key else None
    if ctx.use_crn_key:
        ctx.od_idx += 2
    ctx.vgrp_rp_d = ctx.out_dev[ctx.od_idx] if ctx.use_vgrp else None
    if ctx.use_vgrp:
        ctx.od_idx += 1
    ctx.open_win4_d = ctx.out_dev[ctx.od_idx] if ctx.outs_open_win4 is not None else None
    if ctx.outs_open_win4 is not None:
        ctx.od_idx += 1
    ctx.dama_win4_d = ctx.out_dev[ctx.od_idx] if ctx.outs_dama_win4 is not None else None
    if ctx.outs_dama_win4 is not None:
        ctx.od_idx += 1
    ctx.riichi_decl4_d = ctx.out_dev[ctx.od_idx] if ctx.outs_riichi_decl4 is not None else None
    if ctx.outs_riichi_decl4 is not None:
        ctx.od_idx += 1
    ctx.gae_lam_inter_d = ctx.out_dev[ctx.od_idx] if self._use_decoupled_gae_inter else None
    if self._use_decoupled_gae_inter:
        ctx.od_idx += 1
    ctx.opp_cv_scale_d = ctx.out_dev[ctx.od_idx] if self._use_qboost_4seat else None
    if self._use_qboost_4seat:
        ctx.od_idx += 1
    ctx.u4_seat_prof_d = ctx.out_dev[ctx.od_idx] if self._use_multi_utility else None
    ctx.boot_u4_seat_prof_d = ctx.out_dev[ctx.od_idx + 1] if self._use_multi_utility else None
    if self._use_multi_utility:
        ctx.od_idx += 2
    ctx.draw_obs_d = ctx.out_dev[ctx.od_idx] if ctx.has_draw_cv37_views else None
    ctx.draw_u37_d = ctx.out_dev[ctx.od_idx + 1] if ctx.has_draw_cv37_views else None
    ctx.draw_is_new_d = ctx.out_dev[ctx.od_idx + 2] if ctx.has_draw_cv37_views else None
    ctx.draw_seat_d = ctx.out_dev[ctx.od_idx + 3] if ctx.has_draw_cv37_views else None
    if ctx.has_draw_cv37_views:
        ctx.od_idx += 4
    ctx.outcomes_tb = StepOutcome(
        term_done=ctx.out_dev[0],
        kyoku_done=ctx.out_dev[1],
        term_rank4=ctx.out_dev[2],
        ds4_pts=self._scale_ds4_pts(ctx.out_dev[3]),
        crn_key=ctx.crn_key_d,
        kyoku_vgrp_rp_abs=ctx.vgrp_rp_d,
        crn_beta_lag=ctx.crn_beta_lag_d,
        open_win4=ctx.open_win4_d,
        riichi_decl4=ctx.riichi_decl4_d,
        gae_lam_inter=ctx.gae_lam_inter_d,
        dama_win4=ctx.dama_win4_d,
        opp_cv_scale=ctx.opp_cv_scale_d,
        u4_seat_prof_id=ctx.u4_seat_prof_d,
        boot_u4_seat_prof_id=ctx.boot_u4_seat_prof_d,
        draw_obs_tile37=ctx.draw_obs_d,
        draw_u37_u8=ctx.draw_u37_d,
        draw_is_new=ctx.draw_is_new_d,
        draw_seat=ctx.draw_seat_d,
    )
    ctx.boot_tuple = tuple(b for b in ctx.boot_pkts if b is not None)
    assert len(ctx.boot_tuple) == ctx.C
    ctx.compact_g_d = ctx.out_dev[ctx.od_idx] if ctx.ema_compact_pair is not None else None
    ctx.compact_inv_d = ctx.out_dev[ctx.od_idx + 1] if ctx.ema_compact_pair is not None else None
    ctx.si_raw_all = None
    if self._use_single_interv:
        assert self._si_concat_cohorts_fn is not None
        ctx.si_raw_all = self._si_concat_cohorts_fn(
            tuple(self._si_cohort_bufs), tuple(ctx.si_seg_spent_init_c)
        )
    for _omp_loop_40 in ctx.si_recs_c:
        ctx._lst_si = _omp_loop_40
        ctx._lst_si.clear()
    ctx.si_seg_spent_init_c.clear()
    ctx.si_sweep_kw = {"si_raw": ctx.si_raw_all} if self._use_single_interv else {}
    self._last_gen_used_pipelined_sweep = ctx.can_pipeline_sweeps
    self._last_gen_used_donated_raw1_ring = ctx.use_donated_raw1_ring
    self._last_gen_pipelined_groups = ctx.n_pipe_total if ctx.can_pipeline_sweeps else 0
    self._last_gen_pipelined_k = ctx.K_pipe if ctx.can_pipeline_sweeps else 0
    self._last_gen_skipped_belief_targets = ctx.skip_belief_targets
    self._last_gen_used_lean_raw1 = bool(ctx.use_flat_rollout_selfplay and ctx.can_lean_raw1)
    self._last_gen_deferred_league_actor_ema = ctx.defer_pipe_actor_ema
    self._last_gen_used_cpp_fused_pack_stage = ctx.use_cpp_fused_pack_stage
    self._last_gen_used_split_flat_rollout = ctx.use_split_flat_1opp or ctx.use_split_flat_3opp
    self._last_gen_used_cpp_tv_uniform_into = ctx.use_cpp_tv_uniform_into
    self._last_gen_used_1barrier_step_pack = ctx.used_1barrier_this_gen
    self._last_gen_used_1barrier_3opp_step_pack = ctx.used_1barrier_3opp_this_gen
    self._last_gen_skipped_priv_extra = bool(ctx.pkts_all.priv_extra_bf16 is None)
