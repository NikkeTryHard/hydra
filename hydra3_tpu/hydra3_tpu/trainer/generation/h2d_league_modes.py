from __future__ import annotations

import numpy as np

from ..league_metrics_helpers import _put_one, _put_part_league_step, _put_raw_step, _put_tuple
from .state import GenerationState


def h2d_mode_flat_part_multi(self, ctx: GenerationState):
    ctx.h2d_flat_1, ctx.h2d_strag_res_m = ctx.h2d_host_payload
    ctx.h2d_comb_slot_np, ctx.h2d_opp_dom_inf = ctx.h2d_extra_c
    assert ctx.strag_scatter_fn is not None and ctx.actor_inf is not None
    ctx.h2d_strag_dev_m = tuple(
        (
            opp_s_inf,
            *_put_tuple(
                (fs_arr, np.int32(wo), np.int32(ns)),
                self._sharding,
                is_cpu=ctx.is_cpu_dev,
            ),
        )
        for opp_s_inf, fs_arr, wo, ns in ctx.h2d_strag_res_m
    )
    if ctx.h2d_use_si_step:
        assert (
            ctx.h2d_si_st_c is not None
            and ctx.h2d_si_ho_d is not None
            and ctx.h2d_si_aux_np is not None
        )
        if ctx.use_split_flat_1opp:
            assert ctx.flat_rollout_split_si_fn is not None
            if ctx.h2d_si_pend_td_np is not None:
                ctx.h2d_bf16_d, ctx.h2d_tail_d, ctx.h2d_hg_d, ctx.h2d_td_d = _put_tuple(
                    (
                        ctx.h2d_flat_1[0],
                        ctx.h2d_flat_1[1],
                        ctx.h2d_si_aux_np,
                        ctx.h2d_si_pend_td_np,
                    ),
                    self._sharding,
                    is_cpu=ctx.is_cpu_dev,
                )
            else:
                ctx.h2d_bf16_d, ctx.h2d_tail_d, ctx.h2d_hg_d = _put_tuple(
                    (ctx.h2d_flat_1[0], ctx.h2d_flat_1[1], ctx.h2d_si_aux_np),
                    self._sharding,
                    is_cpu=ctx.is_cpu_dev,
                )
                ctx.h2d_td_d = ctx.h2d__si_td_d()
            if ctx.h2d_save_pkt:
                ctx.pkts_c[ctx.h2d_cohort_idx].append(
                    ((ctx.h2d_bf16_d, ctx.h2d_tail_d), ctx.h2d_strag_dev_m)
                )
                ctx.pkt_kinds_c[ctx.h2d_cohort_idx].append(ctx.h2d_mode_c)
            (
                ctx.rng_key,
                ctx.h2d_both_ch_d,
                ctx.h2d_both_lp_d,
                ctx.h2d_next_si_st,
                ctx.h2d_si_rec,
            ) = ctx.flat_rollout_split_si_fn(
                ctx.actor_inf,
                ctx.h2d_opp_dom_inf,
                ctx.h2d_bf16_d,
                ctx.h2d_tail_d,
                ctx.rng_key,
                self._temp_one_d,
                ctx.h2d_si_st_c,
                ctx.h2d_hg_d,
                ctx.h2d_td_d,
                ctx.h2d_si_ho_d,
            )
        else:
            assert ctx.flat_rollout_si_fn is not None
            if ctx.h2d_si_pend_td_np is not None:
                ctx.h2d_flat_1_d, ctx.h2d_hg_d, ctx.h2d_td_d = _put_tuple(
                    (ctx.h2d_flat_1, ctx.h2d_si_aux_np, ctx.h2d_si_pend_td_np),
                    self._sharding,
                    is_cpu=ctx.is_cpu_dev,
                )
            else:
                ctx.h2d_flat_1_d, ctx.h2d_hg_d = _put_tuple(
                    (ctx.h2d_flat_1, ctx.h2d_si_aux_np),
                    self._sharding,
                    is_cpu=ctx.is_cpu_dev,
                )
                ctx.h2d_td_d = ctx.h2d__si_td_d()
            if ctx.h2d_save_pkt:
                ctx.pkts_c[ctx.h2d_cohort_idx].append((ctx.h2d_flat_1_d, ctx.h2d_strag_dev_m))
                ctx.pkt_kinds_c[ctx.h2d_cohort_idx].append(ctx.h2d_mode_c)
            (
                ctx.rng_key,
                ctx.h2d_both_ch_d,
                ctx.h2d_both_lp_d,
                ctx.h2d_next_si_st,
                ctx.h2d_si_rec,
            ) = ctx.flat_rollout_si_fn(
                ctx.actor_inf,
                ctx.h2d_opp_dom_inf,
                ctx.h2d_flat_1_d,
                ctx.rng_key,
                self._temp_one_d,
                ctx.h2d_si_st_c,
                ctx.h2d_hg_d,
                ctx.h2d_td_d,
                ctx.h2d_si_ho_d,
            )
        self._si_state[ctx.h2d_cohort_idx] = ctx.h2d_next_si_st
        ctx.si_recs_c[ctx.h2d_cohort_idx].append(ctx.h2d_si_rec)
    elif ctx.use_split_flat_1opp:
        assert ctx.flat_rollout_split_fn is not None
        ctx.h2d_bf16_d, ctx.h2d_tail_d = _put_tuple(
            ctx.h2d_flat_1, self._sharding, is_cpu=ctx.is_cpu_dev
        )
        if ctx.h2d_save_pkt:
            ctx.pkts_c[ctx.h2d_cohort_idx].append(
                ((ctx.h2d_bf16_d, ctx.h2d_tail_d), ctx.h2d_strag_dev_m)
            )
            ctx.pkt_kinds_c[ctx.h2d_cohort_idx].append(ctx.h2d_mode_c)
        ctx.rng_key, ctx.h2d_both_ch_d, ctx.h2d_both_lp_d = ctx.flat_rollout_split_fn(
            ctx.actor_inf,
            ctx.h2d_opp_dom_inf,
            ctx.h2d_bf16_d,
            ctx.h2d_tail_d,
            ctx.rng_key,
            self._temp_one_d,
        )
    else:
        assert ctx.flat_rollout_fn is not None
        ctx.h2d_flat_1_d = _put_one(ctx.h2d_flat_1, self._sharding, is_cpu=ctx.is_cpu_dev)
        if ctx.h2d_save_pkt:
            ctx.pkts_c[ctx.h2d_cohort_idx].append((ctx.h2d_flat_1_d, ctx.h2d_strag_dev_m))
            ctx.pkt_kinds_c[ctx.h2d_cohort_idx].append(ctx.h2d_mode_c)
        ctx.rng_key, ctx.h2d_both_ch_d, ctx.h2d_both_lp_d = ctx.flat_rollout_fn(
            ctx.actor_inf,
            ctx.h2d_opp_dom_inf,
            ctx.h2d_flat_1_d,
            ctx.rng_key,
            self._temp_one_d,
        )
    for _omp_loop_14 in ctx.h2d_strag_dev_m:
        (ctx.h2d_opp_s_inf, ctx.h2d_flat_s_d, ctx.h2d_wo_d, ctx.h2d_ns_d) = _omp_loop_14
        ctx.rng_key, ctx.h2d_both_ch_d, ctx.h2d_both_lp_d = ctx.strag_scatter_fn(
            ctx.h2d_opp_s_inf,
            ctx.h2d_flat_s_d,
            ctx.h2d_both_ch_d,
            ctx.h2d_both_lp_d,
            ctx.h2d_wo_d,
            ctx.h2d_ns_d,
            ctx.rng_key,
            self._temp_one_d,
        )
    ctx.h2d_signal_and_prefetch(ctx.h2d_both_ch_d)
    ctx.both_lp_c[ctx.h2d_cohort_idx].append(ctx.h2d_both_lp_d)
    return ("flat_part", ctx.h2d_both_ch_d, ctx.h2d_comb_slot_np)


def h2d_mode_full_league_ovf(self, ctx: GenerationState):
    ctx.h2d_v_c_h, ctx.h2d_is_frz_h = ctx.h2d_host_payload
    ctx.h2d_a_ro_c, ctx.h2d_opp_ro_c = ctx.h2d_extra_c
    ctx.h2d_pkt_c = _put_raw_step(
        ctx.h2d_v_c_h, self._sharding, dummy_belief_dev=ctx.dummy_belief_dev
    )
    ctx.h2d_frz_d = _put_one(ctx.h2d_is_frz_h, self._sharding, is_cpu=ctx.is_cpu_dev)
    if ctx.h2d_save_pkt:
        ctx.pkts_c[ctx.h2d_cohort_idx].append(ctx.h2d_pkt_c)
        ctx.pkt_kinds_c[ctx.h2d_cohort_idx].append(ctx.h2d_mode_c)
    if ctx.h2d_use_si_step:
        assert (
            self._rollout_step_league_full_w8_si is not None
            and ctx.h2d_si_st_c is not None
            and ctx.h2d_si_ho_d is not None
        )
        ctx.h2d_hero_ovf_d = _put_one(~ctx.h2d_is_frz_h, self._sharding, is_cpu=ctx.is_cpu_dev)
        (
            ctx.rng_key,
            ctx.h2d_ch_local_d,
            ctx.h2d_old_lp_d,
            _,
            ctx.h2d_next_si_st,
            ctx.h2d_si_rec,
        ) = self._rollout_step_league_full_w8_si(
            ctx.h2d_a_ro_c,
            ctx.h2d_opp_ro_c,
            ctx.h2d_pkt_c,
            ctx.rng_key,
            ctx.h2d_frz_d,
            ctx.h2d_hero_ovf_d,
            ctx.h2d_si_st_c,
            ctx.h2d__si_td_d(),
            ctx.h2d_si_ho_d,
        )
        self._si_state[ctx.h2d_cohort_idx] = ctx.h2d_next_si_st
        ctx.si_recs_c[ctx.h2d_cohort_idx].append(ctx.h2d_si_rec)
    else:
        ctx.rng_key, ctx.h2d_ch_local_d, ctx.h2d_old_lp_d, _ = self._rollout_step_league_full_w8(
            ctx.h2d_a_ro_c,
            ctx.h2d_opp_ro_c,
            ctx.h2d_pkt_c,
            ctx.rng_key,
            ctx.h2d_frz_d,
        )
    ctx.h2d_both_lp_pad = (
        self._ovf_pad_lp(ctx.h2d_old_lp_d)
        if self._flat_league_total_rows > ctx.Bc
        else ctx.h2d_old_lp_d
    )
    ctx.h2d_signal_and_prefetch(ctx.h2d_ch_local_d)
    ctx.both_lp_c[ctx.h2d_cohort_idx].append(ctx.h2d_both_lp_pad)
    return ("direct_flat", ctx.h2d_ch_local_d, None)


def h2d_mode_multi_slot_ovf(self, ctx: GenerationState):
    ctx.h2d_v_c_h, ctx.h2d_slot_masks_h = ctx.h2d_host_payload
    ctx.h2d_a_ro_c = ctx.h2d_extra_c
    ctx.h2d_pkt_c = _put_raw_step(
        ctx.h2d_v_c_h, self._sharding, dummy_belief_dev=ctx.dummy_belief_dev
    )
    if ctx.h2d_save_pkt:
        ctx.pkts_c[ctx.h2d_cohort_idx].append(ctx.h2d_pkt_c)
        ctx.pkt_kinds_c[ctx.h2d_cohort_idx].append(ctx.h2d_mode_c)
    ctx.h2d_ch_acc_d = None
    ctx.h2d_lp_acc_d = None
    for _omp_loop_15 in enumerate(ctx.h2d_slot_masks_h):
        (ctx.h2d_idx_s, (ctx.h2d_opp_ro_k, ctx.h2d_mask_h)) = _omp_loop_15
        ctx.h2d_m_k = _put_one(ctx.h2d_mask_h, self._sharding, is_cpu=ctx.is_cpu_dev)
        if ctx.h2d_idx_s == 0 and ctx.h2d_use_si_step:
            assert (
                self._rollout_step_league_full_w8_si is not None
                and ctx.h2d_si_st_c is not None
                and ctx.h2d_si_ho_d is not None
                and ctx.h2d_si_aux_np is not None
            )
            ctx.h2d_si_hm_d = _put_one(ctx.h2d_si_aux_np, self._sharding, is_cpu=ctx.is_cpu_dev)
            (
                ctx.rng_key,
                ctx.h2d_ch_k,
                ctx.h2d_lp_k,
                _,
                ctx.h2d_next_si_st,
                ctx.h2d_si_rec,
            ) = self._rollout_step_league_full_w8_si(
                ctx.h2d_a_ro_c,
                ctx.h2d_opp_ro_k,
                ctx.h2d_pkt_c,
                ctx.rng_key,
                ctx.h2d_m_k,
                ctx.h2d_si_hm_d,
                ctx.h2d_si_st_c,
                ctx.h2d__si_td_d(),
                ctx.h2d_si_ho_d,
            )
            self._si_state[ctx.h2d_cohort_idx] = ctx.h2d_next_si_st
            ctx.si_recs_c[ctx.h2d_cohort_idx].append(ctx.h2d_si_rec)
        else:
            ctx.rng_key, ctx.h2d_ch_k, ctx.h2d_lp_k, _ = self._rollout_step_league_full_w8(
                ctx.h2d_a_ro_c,
                ctx.h2d_opp_ro_k,
                ctx.h2d_pkt_c,
                ctx.rng_key,
                ctx.h2d_m_k,
            )
        if ctx.h2d_idx_s == 0 or ctx.h2d_ch_acc_d is None or ctx.h2d_lp_acc_d is None:
            ctx.h2d_ch_acc_d, ctx.h2d_lp_acc_d = ctx.h2d_ch_k, ctx.h2d_lp_k
        else:
            ctx.h2d_ch_acc_d, ctx.h2d_lp_acc_d = self._ovf_merge_slot(
                ctx.h2d_m_k,
                ctx.h2d_ch_k,
                ctx.h2d_lp_k,
                ctx.h2d_ch_acc_d,
                ctx.h2d_lp_acc_d,
            )
    assert ctx.h2d_ch_acc_d is not None and ctx.h2d_lp_acc_d is not None
    ctx.h2d_both_lp_pad = (
        self._ovf_pad_lp(ctx.h2d_lp_acc_d)
        if self._flat_league_total_rows > ctx.Bc
        else ctx.h2d_lp_acc_d
    )
    ctx.h2d_signal_and_prefetch(ctx.h2d_ch_acc_d)
    ctx.both_lp_c[ctx.h2d_cohort_idx].append(ctx.h2d_both_lp_pad)
    return ("direct_flat", ctx.h2d_ch_acc_d, None)


def h2d_mode_multi_slot_league(self, ctx: GenerationState):
    ctx.h2d_v_c_h, ctx.h2d_is_frz_h, ctx.h2d_slot_masks_h = ctx.h2d_host_payload
    ctx.h2d_a_ro_c = ctx.h2d_extra_c
    ctx.h2d_pkt_c = _put_raw_step(
        ctx.h2d_v_c_h, self._sharding, dummy_belief_dev=ctx.dummy_belief_dev
    )
    ctx.h2d_frz_all_d = _put_one(ctx.h2d_is_frz_h, self._sharding)
    if ctx.h2d_save_pkt:
        ctx.pkts_c[ctx.h2d_cohort_idx].append(ctx.h2d_pkt_c)
        ctx.pkt_kinds_c[ctx.h2d_cohort_idx].append(ctx.h2d_mode_c)
    ctx.h2d_ch_acc_d = None
    ctx.h2d_lp_acc_d = None
    for _omp_loop_16 in enumerate(ctx.h2d_slot_masks_h):
        (ctx.h2d_idx_s, (ctx.h2d_opp_ro_k, ctx.h2d_mask_h)) = _omp_loop_16
        ctx.h2d_m_k = _put_one(ctx.h2d_mask_h, self._sharding)
        if ctx.h2d_idx_s == 0 and ctx.h2d_use_si_step:
            assert (
                self._rollout_step_league_full_w8_si is not None
                and ctx.h2d_si_st_c is not None
                and ctx.h2d_si_ho_d is not None
            )
            (
                ctx.rng_key,
                ctx.h2d_ch_k,
                ctx.h2d_lp_k,
                _,
                ctx.h2d_next_si_st,
                ctx.h2d_si_rec,
            ) = self._rollout_step_league_full_w8_si(
                ctx.h2d_a_ro_c,
                ctx.h2d_opp_ro_k,
                ctx.h2d_pkt_c,
                ctx.rng_key,
                ctx.h2d_m_k,
                ~ctx.h2d_frz_all_d,
                ctx.h2d_si_st_c,
                ctx.h2d__si_td_d(),
                ctx.h2d_si_ho_d,
            )
            self._si_state[ctx.h2d_cohort_idx] = ctx.h2d_next_si_st
            ctx.si_recs_c[ctx.h2d_cohort_idx].append(ctx.h2d_si_rec)
        else:
            ctx.rng_key, ctx.h2d_ch_k, ctx.h2d_lp_k, _ = self._rollout_step_league_full_w8(
                ctx.h2d_a_ro_c,
                ctx.h2d_opp_ro_k,
                ctx.h2d_pkt_c,
                ctx.rng_key,
                ctx.h2d_m_k,
            )
        if ctx.h2d_idx_s == 0 or ctx.h2d_ch_acc_d is None or ctx.h2d_lp_acc_d is None:
            ctx.h2d_ch_acc_d, ctx.h2d_lp_acc_d = ctx.h2d_ch_k, ctx.h2d_lp_k
        else:
            ctx.h2d_ch_acc_d, ctx.h2d_lp_acc_d = self._ovf_merge_slot(
                ctx.h2d_m_k,
                ctx.h2d_ch_k,
                ctx.h2d_lp_k,
                ctx.h2d_ch_acc_d,
                ctx.h2d_lp_acc_d,
            )
    assert ctx.h2d_ch_acc_d is not None and ctx.h2d_lp_acc_d is not None
    ctx.h2d_hero_d = ~ctx.h2d_frz_all_d
    ctx.h2d_signal_and_prefetch(ctx.h2d_ch_acc_d)
    ctx.ch_local_c[ctx.h2d_cohort_idx].append(ctx.h2d_ch_acc_d)
    ctx.old_lp_c[ctx.h2d_cohort_idx].append(ctx.h2d_lp_acc_d)
    ctx.hero_c[ctx.h2d_cohort_idx].append(ctx.h2d_hero_d)
    return ("legacy", ctx.h2d_ch_acc_d, None)


def h2d_mode_part(self, ctx: GenerationState):
    ctx.h2d_part_h, ctx.h2d_v_c_h = ctx.h2d_host_payload
    ctx.h2d_a_ro_c, ctx.h2d_opp_ro_c = ctx.h2d_extra_c
    ctx.h2d_pkt_c = _put_part_league_step(
        ctx.h2d_part_h,
        ctx.h2d_v_c_h,
        self._sharding,
        unused_tail_dev=ctx.part_unused_tail,
        dummy_belief_dev=ctx.dummy_belief_dev,
    )
    if ctx.h2d_save_pkt:
        ctx.pkts_c[ctx.h2d_cohort_idx].append(ctx.h2d_pkt_c)
        ctx.pkt_kinds_c[ctx.h2d_cohort_idx].append(ctx.h2d_mode_c)
    if ctx.h2d_use_si_step:
        assert (
            self._rollout_step_league_part_compact_si is not None
            and ctx.h2d_si_st_c is not None
            and ctx.h2d_si_ho_d is not None
            and ctx.h2d_si_aux_np is not None
        )
        ctx.h2d_hg_d = _put_one(ctx.h2d_si_aux_np, self._sharding, is_cpu=ctx.is_cpu_dev)
        (
            ctx.rng_key,
            ctx.h2d_ch_local_d,
            ctx.h2d_old_lp_d,
            ctx.h2d_hero_d,
            ctx.h2d_next_si_st,
            ctx.h2d_si_rec,
        ) = self._rollout_step_league_part_compact_si(
            ctx.h2d_a_ro_c,
            ctx.h2d_opp_ro_c,
            ctx.h2d_pkt_c,
            ctx.rng_key,
            ctx.h2d_si_st_c,
            ctx.h2d_hg_d,
            ctx.h2d__si_td_d(),
            ctx.h2d_si_ho_d,
        )
        self._si_state[ctx.h2d_cohort_idx] = ctx.h2d_next_si_st
        ctx.si_recs_c[ctx.h2d_cohort_idx].append(ctx.h2d_si_rec)
    else:
        ctx.rng_key, ctx.h2d_ch_local_d, ctx.h2d_old_lp_d, ctx.h2d_hero_d = (
            self._rollout_step_league_part_compact(
                ctx.h2d_a_ro_c, ctx.h2d_opp_ro_c, ctx.h2d_pkt_c, ctx.rng_key
            )
        )
    ctx.h2d_signal_and_prefetch(ctx.h2d_ch_local_d)
    ctx.ch_local_c[ctx.h2d_cohort_idx].append(ctx.h2d_ch_local_d)
    ctx.old_lp_c[ctx.h2d_cohort_idx].append(ctx.h2d_old_lp_d)
    ctx.hero_c[ctx.h2d_cohort_idx].append(ctx.h2d_hero_d)
    return ("legacy", ctx.h2d_ch_local_d, None)


def h2d_mode_full_league(self, ctx: GenerationState):
    ctx.h2d_v_c_h, ctx.h2d_is_frz_h = ctx.h2d_host_payload
    ctx.h2d_a_ro_c, ctx.h2d_opp_ro_c = ctx.h2d_extra_c
    ctx.h2d_pkt_c = _put_raw_step(
        ctx.h2d_v_c_h, self._sharding, dummy_belief_dev=ctx.dummy_belief_dev
    )
    ctx.h2d_frz_d = _put_tuple((ctx.h2d_is_frz_h,), self._sharding)[0]
    if ctx.h2d_save_pkt:
        ctx.pkts_c[ctx.h2d_cohort_idx].append(ctx.h2d_pkt_c)
        ctx.pkt_kinds_c[ctx.h2d_cohort_idx].append(ctx.h2d_mode_c)
    if ctx.h2d_use_si_step:
        assert (
            self._rollout_step_league_full_w8_si is not None
            and ctx.h2d_si_st_c is not None
            and ctx.h2d_si_ho_d is not None
        )
        (
            ctx.rng_key,
            ctx.h2d_ch_local_d,
            ctx.h2d_old_lp_d,
            ctx.h2d_hero_d,
            ctx.h2d_next_si_st,
            ctx.h2d_si_rec,
        ) = self._rollout_step_league_full_w8_si(
            ctx.h2d_a_ro_c,
            ctx.h2d_opp_ro_c,
            ctx.h2d_pkt_c,
            ctx.rng_key,
            ctx.h2d_frz_d,
            ~ctx.h2d_frz_d,
            ctx.h2d_si_st_c,
            ctx.h2d__si_td_d(),
            ctx.h2d_si_ho_d,
        )
        self._si_state[ctx.h2d_cohort_idx] = ctx.h2d_next_si_st
        ctx.si_recs_c[ctx.h2d_cohort_idx].append(ctx.h2d_si_rec)
    else:
        ctx.rng_key, ctx.h2d_ch_local_d, ctx.h2d_old_lp_d, ctx.h2d_hero_d = (
            self._rollout_step_league_full_w8(
                ctx.h2d_a_ro_c,
                ctx.h2d_opp_ro_c,
                ctx.h2d_pkt_c,
                ctx.rng_key,
                ctx.h2d_frz_d,
            )
        )
    ctx.h2d_signal_and_prefetch(ctx.h2d_ch_local_d)
    ctx.ch_local_c[ctx.h2d_cohort_idx].append(ctx.h2d_ch_local_d)
    ctx.old_lp_c[ctx.h2d_cohort_idx].append(ctx.h2d_old_lp_d)
    ctx.hero_c[ctx.h2d_cohort_idx].append(ctx.h2d_hero_d)
    return ("legacy", ctx.h2d_ch_local_d, None)
