from __future__ import annotations

import numpy as np

from ..league_metrics_helpers import _put_one, _put_tuple
from .state import GenerationState


def h2d_mode_flat_selfplay_raw1(self, ctx: GenerationState):
    assert ctx.actor_inf is not None
    if ctx.h2d_use_si_step:
        assert ctx.flat_selfplay_si_fn is not None and ctx.h2d_si_st_c is not None
        assert ctx.h2d_si_ho_d is not None
        if ctx.h2d_si_pend_td_np is not None:
            ctx.h2d_bf16_d, ctx.h2d_tail_d, ctx.h2d_td_d = _put_tuple(
                (ctx.h2d_host_payload[0], ctx.h2d_host_payload[1], ctx.h2d_si_pend_td_np),
                self._sharding,
                is_cpu=ctx.is_cpu_dev,
            )
        else:
            ctx.h2d_bf16_d, ctx.h2d_tail_d = _put_tuple(
                ctx.h2d_host_payload, self._sharding, is_cpu=ctx.is_cpu_dev
            )
            ctx.h2d_td_d = ctx.h2d__si_td_d()
        (
            ctx.rng_key,
            ctx.h2d_ch_local_d,
            ctx.h2d_old_lp_d,
            ctx.h2d_next_si_st,
            ctx.h2d_si_rec,
        ) = ctx.flat_selfplay_si_fn(
            ctx.actor_inf,
            ctx.h2d_bf16_d,
            ctx.h2d_tail_d,
            ctx.rng_key,
            self._temp_one_d,
            ctx.h2d_si_st_c,
            ctx.h2d_td_d,
            ctx.h2d_si_ho_d,
        )
        self._si_state[ctx.h2d_cohort_idx] = ctx.h2d_next_si_st
        ctx.si_recs_c[ctx.h2d_cohort_idx].append(ctx.h2d_si_rec)
    else:
        assert ctx.flat_selfplay_fn is not None
        ctx.h2d_bf16_d, ctx.h2d_tail_d = _put_tuple(
            ctx.h2d_host_payload, self._sharding, is_cpu=ctx.is_cpu_dev
        )
        ctx.rng_key, ctx.h2d_ch_local_d, ctx.h2d_old_lp_d = ctx.flat_selfplay_fn(
            ctx.actor_inf, ctx.h2d_bf16_d, ctx.h2d_tail_d, ctx.rng_key, self._temp_one_d
        )
    ctx.h2d_signal_and_prefetch(ctx.h2d_ch_local_d)
    ctx.raw1_bf16_c[ctx.h2d_cohort_idx].append(ctx.h2d_bf16_d)
    ctx.raw1_tail_c[ctx.h2d_cohort_idx].append(ctx.h2d_tail_d)
    ctx.ch_local_c[ctx.h2d_cohort_idx].append(ctx.h2d_ch_local_d)
    ctx.old_lp_c[ctx.h2d_cohort_idx].append(ctx.h2d_old_lp_d)
    return ("legacy", ctx.h2d_ch_local_d, None)


def h2d_mode_flat_part_3opp(self, ctx: GenerationState):
    ctx.h2d_comb_slot_np, (ctx.h2d_opp0_inf, ctx.h2d_opp1_inf, ctx.h2d_opp2_inf) = ctx.h2d_extra_c
    assert ctx.actor_inf is not None
    if ctx.h2d_use_si_step:
        assert (
            ctx.h2d_si_st_c is not None
            and ctx.h2d_si_ho_d is not None
            and ctx.h2d_si_aux_np is not None
        )
        if ctx.use_split_flat_3opp:
            assert ctx.flat_rollout_3opp_split_si_fn is not None
            if ctx.h2d_si_pend_td_np is not None:
                ctx.h2d_bf16_d, ctx.h2d_tail_d, ctx.h2d_hg_d, ctx.h2d_td_d = _put_tuple(
                    (
                        ctx.h2d_host_payload[0],
                        ctx.h2d_host_payload[1],
                        ctx.h2d_si_aux_np,
                        ctx.h2d_si_pend_td_np,
                    ),
                    self._sharding,
                    is_cpu=ctx.is_cpu_dev,
                )
            else:
                ctx.h2d_bf16_d, ctx.h2d_tail_d, ctx.h2d_hg_d = _put_tuple(
                    (ctx.h2d_host_payload[0], ctx.h2d_host_payload[1], ctx.h2d_si_aux_np),
                    self._sharding,
                    is_cpu=ctx.is_cpu_dev,
                )
                ctx.h2d_td_d = ctx.h2d__si_td_d()
            if ctx.h2d_save_pkt:
                ctx.pkts_c[ctx.h2d_cohort_idx].append((ctx.h2d_bf16_d, ctx.h2d_tail_d))
                ctx.pkt_kinds_c[ctx.h2d_cohort_idx].append(ctx.h2d_mode_c)
            (
                ctx.rng_key,
                ctx.h2d_both_ch_d,
                ctx.h2d_both_lp_d,
                ctx.h2d_next_si_st,
                ctx.h2d_si_rec,
            ) = ctx.flat_rollout_3opp_split_si_fn(
                ctx.actor_inf,
                ctx.h2d_opp0_inf,
                ctx.h2d_opp1_inf,
                ctx.h2d_opp2_inf,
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
            assert ctx.flat_rollout_3opp_si_fn is not None
            if ctx.h2d_si_pend_td_np is not None:
                ctx.h2d_pkt_c, ctx.h2d_hg_d, ctx.h2d_td_d = _put_tuple(
                    (ctx.h2d_host_payload, ctx.h2d_si_aux_np, ctx.h2d_si_pend_td_np),
                    self._sharding,
                    is_cpu=ctx.is_cpu_dev,
                )
            else:
                ctx.h2d_pkt_c, ctx.h2d_hg_d = _put_tuple(
                    (ctx.h2d_host_payload, ctx.h2d_si_aux_np),
                    self._sharding,
                    is_cpu=ctx.is_cpu_dev,
                )
                ctx.h2d_td_d = ctx.h2d__si_td_d()
            if ctx.h2d_save_pkt:
                ctx.pkts_c[ctx.h2d_cohort_idx].append(ctx.h2d_pkt_c)
                ctx.pkt_kinds_c[ctx.h2d_cohort_idx].append(ctx.h2d_mode_c)
            (
                ctx.rng_key,
                ctx.h2d_both_ch_d,
                ctx.h2d_both_lp_d,
                ctx.h2d_next_si_st,
                ctx.h2d_si_rec,
            ) = ctx.flat_rollout_3opp_si_fn(
                ctx.actor_inf,
                ctx.h2d_opp0_inf,
                ctx.h2d_opp1_inf,
                ctx.h2d_opp2_inf,
                ctx.h2d_pkt_c,
                ctx.rng_key,
                self._temp_one_d,
                ctx.h2d_si_st_c,
                ctx.h2d_hg_d,
                ctx.h2d_td_d,
                ctx.h2d_si_ho_d,
            )
        self._si_state[ctx.h2d_cohort_idx] = ctx.h2d_next_si_st
        ctx.si_recs_c[ctx.h2d_cohort_idx].append(ctx.h2d_si_rec)
    elif ctx.use_split_flat_3opp:
        assert ctx.flat_rollout_3opp_split_fn is not None
        ctx.h2d_bf16_d, ctx.h2d_tail_d = _put_tuple(
            ctx.h2d_host_payload, self._sharding, is_cpu=ctx.is_cpu_dev
        )
        if ctx.h2d_save_pkt:
            ctx.pkts_c[ctx.h2d_cohort_idx].append((ctx.h2d_bf16_d, ctx.h2d_tail_d))
            ctx.pkt_kinds_c[ctx.h2d_cohort_idx].append(ctx.h2d_mode_c)
        ctx.rng_key, ctx.h2d_both_ch_d, ctx.h2d_both_lp_d = ctx.flat_rollout_3opp_split_fn(
            ctx.actor_inf,
            ctx.h2d_opp0_inf,
            ctx.h2d_opp1_inf,
            ctx.h2d_opp2_inf,
            ctx.h2d_bf16_d,
            ctx.h2d_tail_d,
            ctx.rng_key,
            self._temp_one_d,
        )
    else:
        assert ctx.flat_rollout_3opp_fn is not None
        ctx.h2d_pkt_c = _put_one(ctx.h2d_host_payload, self._sharding, is_cpu=ctx.is_cpu_dev)
        if ctx.h2d_save_pkt:
            ctx.pkts_c[ctx.h2d_cohort_idx].append(ctx.h2d_pkt_c)
            ctx.pkt_kinds_c[ctx.h2d_cohort_idx].append(ctx.h2d_mode_c)
        ctx.rng_key, ctx.h2d_both_ch_d, ctx.h2d_both_lp_d = ctx.flat_rollout_3opp_fn(
            ctx.actor_inf,
            ctx.h2d_opp0_inf,
            ctx.h2d_opp1_inf,
            ctx.h2d_opp2_inf,
            ctx.h2d_pkt_c,
            ctx.rng_key,
            self._temp_one_d,
        )
    ctx.h2d_signal_and_prefetch(ctx.h2d_both_ch_d)
    ctx.both_lp_c[ctx.h2d_cohort_idx].append(ctx.h2d_both_lp_d)
    return ("flat_part", ctx.h2d_both_ch_d, ctx.h2d_comb_slot_np)


def h2d_mode_flat_part_3opp_multi(self, ctx: GenerationState):
    ctx.h2d_flat_3_pay, ctx.h2d_strag_res_3 = ctx.h2d_host_payload
    ctx.h2d_comb_slot_np, (ctx.h2d_opp0_inf, ctx.h2d_opp1_inf, ctx.h2d_opp2_inf) = ctx.h2d_extra_c
    assert ctx.strag_scatter_fn is not None and ctx.actor_inf is not None
    ctx.h2d_strag_dev_3 = tuple(
        (
            opp_s_inf,
            *_put_tuple(
                (fs_arr, np.int32(wo), np.int32(ns)),
                self._sharding,
                is_cpu=ctx.is_cpu_dev,
            ),
        )
        for opp_s_inf, fs_arr, wo, ns in ctx.h2d_strag_res_3
    )
    if ctx.h2d_use_si_step:
        assert (
            ctx.h2d_si_st_c is not None
            and ctx.h2d_si_ho_d is not None
            and ctx.h2d_si_aux_np is not None
        )
        if ctx.use_split_flat_3opp:
            assert ctx.flat_rollout_3opp_split_si_fn is not None
            if ctx.h2d_si_pend_td_np is not None:
                ctx.h2d_bf16_d, ctx.h2d_tail_d, ctx.h2d_hg_d, ctx.h2d_td_d = _put_tuple(
                    (
                        ctx.h2d_flat_3_pay[0],
                        ctx.h2d_flat_3_pay[1],
                        ctx.h2d_si_aux_np,
                        ctx.h2d_si_pend_td_np,
                    ),
                    self._sharding,
                    is_cpu=ctx.is_cpu_dev,
                )
            else:
                ctx.h2d_bf16_d, ctx.h2d_tail_d, ctx.h2d_hg_d = _put_tuple(
                    (ctx.h2d_flat_3_pay[0], ctx.h2d_flat_3_pay[1], ctx.h2d_si_aux_np),
                    self._sharding,
                    is_cpu=ctx.is_cpu_dev,
                )
                ctx.h2d_td_d = ctx.h2d__si_td_d()
            if ctx.h2d_save_pkt:
                ctx.pkts_c[ctx.h2d_cohort_idx].append(
                    ((ctx.h2d_bf16_d, ctx.h2d_tail_d), ctx.h2d_strag_dev_3)
                )
                ctx.pkt_kinds_c[ctx.h2d_cohort_idx].append(ctx.h2d_mode_c)
            (
                ctx.rng_key,
                ctx.h2d_both_ch_d,
                ctx.h2d_both_lp_d,
                ctx.h2d_next_si_st,
                ctx.h2d_si_rec,
            ) = ctx.flat_rollout_3opp_split_si_fn(
                ctx.actor_inf,
                ctx.h2d_opp0_inf,
                ctx.h2d_opp1_inf,
                ctx.h2d_opp2_inf,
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
            assert ctx.flat_rollout_3opp_si_fn is not None
            if ctx.h2d_si_pend_td_np is not None:
                ctx.h2d_flat_3_d, ctx.h2d_hg_d, ctx.h2d_td_d = _put_tuple(
                    (ctx.h2d_flat_3_pay, ctx.h2d_si_aux_np, ctx.h2d_si_pend_td_np),
                    self._sharding,
                    is_cpu=ctx.is_cpu_dev,
                )
            else:
                ctx.h2d_flat_3_d, ctx.h2d_hg_d = _put_tuple(
                    (ctx.h2d_flat_3_pay, ctx.h2d_si_aux_np),
                    self._sharding,
                    is_cpu=ctx.is_cpu_dev,
                )
                ctx.h2d_td_d = ctx.h2d__si_td_d()
            if ctx.h2d_save_pkt:
                ctx.pkts_c[ctx.h2d_cohort_idx].append((ctx.h2d_flat_3_d, ctx.h2d_strag_dev_3))
                ctx.pkt_kinds_c[ctx.h2d_cohort_idx].append(ctx.h2d_mode_c)
            (
                ctx.rng_key,
                ctx.h2d_both_ch_d,
                ctx.h2d_both_lp_d,
                ctx.h2d_next_si_st,
                ctx.h2d_si_rec,
            ) = ctx.flat_rollout_3opp_si_fn(
                ctx.actor_inf,
                ctx.h2d_opp0_inf,
                ctx.h2d_opp1_inf,
                ctx.h2d_opp2_inf,
                ctx.h2d_flat_3_d,
                ctx.rng_key,
                self._temp_one_d,
                ctx.h2d_si_st_c,
                ctx.h2d_hg_d,
                ctx.h2d_td_d,
                ctx.h2d_si_ho_d,
            )
        self._si_state[ctx.h2d_cohort_idx] = ctx.h2d_next_si_st
        ctx.si_recs_c[ctx.h2d_cohort_idx].append(ctx.h2d_si_rec)
    elif ctx.use_split_flat_3opp:
        assert ctx.flat_rollout_3opp_split_fn is not None
        ctx.h2d_bf16_d, ctx.h2d_tail_d = _put_tuple(
            ctx.h2d_flat_3_pay, self._sharding, is_cpu=ctx.is_cpu_dev
        )
        if ctx.h2d_save_pkt:
            ctx.pkts_c[ctx.h2d_cohort_idx].append(
                ((ctx.h2d_bf16_d, ctx.h2d_tail_d), ctx.h2d_strag_dev_3)
            )
            ctx.pkt_kinds_c[ctx.h2d_cohort_idx].append(ctx.h2d_mode_c)
        ctx.rng_key, ctx.h2d_both_ch_d, ctx.h2d_both_lp_d = ctx.flat_rollout_3opp_split_fn(
            ctx.actor_inf,
            ctx.h2d_opp0_inf,
            ctx.h2d_opp1_inf,
            ctx.h2d_opp2_inf,
            ctx.h2d_bf16_d,
            ctx.h2d_tail_d,
            ctx.rng_key,
            self._temp_one_d,
        )
    else:
        assert ctx.flat_rollout_3opp_fn is not None
        ctx.h2d_flat_3_d = _put_one(ctx.h2d_flat_3_pay, self._sharding, is_cpu=ctx.is_cpu_dev)
        if ctx.h2d_save_pkt:
            ctx.pkts_c[ctx.h2d_cohort_idx].append((ctx.h2d_flat_3_d, ctx.h2d_strag_dev_3))
            ctx.pkt_kinds_c[ctx.h2d_cohort_idx].append(ctx.h2d_mode_c)
        ctx.rng_key, ctx.h2d_both_ch_d, ctx.h2d_both_lp_d = ctx.flat_rollout_3opp_fn(
            ctx.actor_inf,
            ctx.h2d_opp0_inf,
            ctx.h2d_opp1_inf,
            ctx.h2d_opp2_inf,
            ctx.h2d_flat_3_d,
            ctx.rng_key,
            self._temp_one_d,
        )
    for _omp_loop_13 in ctx.h2d_strag_dev_3:
        (ctx.h2d_opp_s_inf, ctx.h2d_flat_s_d, ctx.h2d_wo_d, ctx.h2d_ns_d) = _omp_loop_13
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


def h2d_mode_flat_part(self, ctx: GenerationState):
    ctx.h2d_comb_slot_np, ctx.h2d_opp_inf_c = ctx.h2d_extra_c
    assert ctx.actor_inf is not None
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
                        ctx.h2d_host_payload[0],
                        ctx.h2d_host_payload[1],
                        ctx.h2d_si_aux_np,
                        ctx.h2d_si_pend_td_np,
                    ),
                    self._sharding,
                    is_cpu=ctx.is_cpu_dev,
                )
            else:
                ctx.h2d_bf16_d, ctx.h2d_tail_d, ctx.h2d_hg_d = _put_tuple(
                    (ctx.h2d_host_payload[0], ctx.h2d_host_payload[1], ctx.h2d_si_aux_np),
                    self._sharding,
                    is_cpu=ctx.is_cpu_dev,
                )
                ctx.h2d_td_d = ctx.h2d__si_td_d()
            if ctx.h2d_save_pkt:
                ctx.pkts_c[ctx.h2d_cohort_idx].append((ctx.h2d_bf16_d, ctx.h2d_tail_d))
                ctx.pkt_kinds_c[ctx.h2d_cohort_idx].append(ctx.h2d_mode_c)
            (
                ctx.rng_key,
                ctx.h2d_both_ch_d,
                ctx.h2d_both_lp_d,
                ctx.h2d_next_si_st,
                ctx.h2d_si_rec,
            ) = ctx.flat_rollout_split_si_fn(
                ctx.actor_inf,
                ctx.h2d_opp_inf_c,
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
                ctx.h2d_pkt_c, ctx.h2d_hg_d, ctx.h2d_td_d = _put_tuple(
                    (ctx.h2d_host_payload, ctx.h2d_si_aux_np, ctx.h2d_si_pend_td_np),
                    self._sharding,
                    is_cpu=ctx.is_cpu_dev,
                )
            else:
                ctx.h2d_pkt_c, ctx.h2d_hg_d = _put_tuple(
                    (ctx.h2d_host_payload, ctx.h2d_si_aux_np),
                    self._sharding,
                    is_cpu=ctx.is_cpu_dev,
                )
                ctx.h2d_td_d = ctx.h2d__si_td_d()
            if ctx.h2d_save_pkt:
                ctx.pkts_c[ctx.h2d_cohort_idx].append(ctx.h2d_pkt_c)
                ctx.pkt_kinds_c[ctx.h2d_cohort_idx].append(ctx.h2d_mode_c)
            (
                ctx.rng_key,
                ctx.h2d_both_ch_d,
                ctx.h2d_both_lp_d,
                ctx.h2d_next_si_st,
                ctx.h2d_si_rec,
            ) = ctx.flat_rollout_si_fn(
                ctx.actor_inf,
                ctx.h2d_opp_inf_c,
                ctx.h2d_pkt_c,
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
            ctx.h2d_host_payload, self._sharding, is_cpu=ctx.is_cpu_dev
        )
        if ctx.h2d_save_pkt:
            ctx.pkts_c[ctx.h2d_cohort_idx].append((ctx.h2d_bf16_d, ctx.h2d_tail_d))
            ctx.pkt_kinds_c[ctx.h2d_cohort_idx].append(ctx.h2d_mode_c)
        ctx.rng_key, ctx.h2d_both_ch_d, ctx.h2d_both_lp_d = ctx.flat_rollout_split_fn(
            ctx.actor_inf,
            ctx.h2d_opp_inf_c,
            ctx.h2d_bf16_d,
            ctx.h2d_tail_d,
            ctx.rng_key,
            self._temp_one_d,
        )
    else:
        assert ctx.flat_rollout_fn is not None
        ctx.h2d_pkt_c = _put_one(ctx.h2d_host_payload, self._sharding, is_cpu=ctx.is_cpu_dev)
        if ctx.h2d_save_pkt:
            ctx.pkts_c[ctx.h2d_cohort_idx].append(ctx.h2d_pkt_c)
            ctx.pkt_kinds_c[ctx.h2d_cohort_idx].append(ctx.h2d_mode_c)
        ctx.rng_key, ctx.h2d_both_ch_d, ctx.h2d_both_lp_d = ctx.flat_rollout_fn(
            ctx.actor_inf,
            ctx.h2d_opp_inf_c,
            ctx.h2d_pkt_c,
            ctx.rng_key,
            self._temp_one_d,
        )
    ctx.h2d_signal_and_prefetch(ctx.h2d_both_ch_d)
    ctx.both_lp_c[ctx.h2d_cohort_idx].append(ctx.h2d_both_lp_d)
    return ("flat_part", ctx.h2d_both_ch_d, ctx.h2d_comb_slot_np)
