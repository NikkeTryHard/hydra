from __future__ import annotations

import jax

from ..league_metrics_helpers import _put_one, _put_raw_step
from .h2d_flat_modes import (
    h2d_mode_flat_part,
    h2d_mode_flat_part_3opp,
    h2d_mode_flat_part_3opp_multi,
    h2d_mode_flat_selfplay_raw1,
)
from .h2d_league_modes import (
    h2d_mode_flat_part_multi,
    h2d_mode_full_league,
    h2d_mode_full_league_ovf,
    h2d_mode_multi_slot_league,
    h2d_mode_multi_slot_ovf,
    h2d_mode_part,
)
from .state import GenerationState


def dispatch_h2d_body(self, ctx: GenerationState, cohort_idx, job, si_meta, signal_and_prefetch):
    ctx.h2d_cohort_idx = cohort_idx
    ctx.h2d_job = job
    ctx.h2d_si_meta = si_meta
    ctx.h2d_signal_and_prefetch = signal_and_prefetch

    ctx.h2d_mode_c, ctx.h2d_host_payload, ctx.h2d_extra_c = ctx.h2d_job
    ctx.h2d_save_pkt = (not ctx.use_host_staged_groups) and (not ctx.use_flat_rollout_selfplay)
    ctx.h2d_use_si_step = self._use_single_interv
    ctx.h2d_si_pend_td_np = ctx.h2d_si_meta[0] if ctx.h2d_si_meta is not None else None
    ctx.h2d_si_aux_np = ctx.h2d_si_meta[1] if ctx.h2d_si_meta is not None else None
    ctx.h2d_si_st_c = self._si_state[ctx.h2d_cohort_idx] if ctx.h2d_use_si_step else None
    ctx.h2d_si_ho_d = self._si_heldout_mask_d[ctx.h2d_cohort_idx] if ctx.h2d_use_si_step else None

    def _si_td_d() -> jax.Array:
        assert self._si_zeros_bc_bool_d is not None
        return (
            _put_one(ctx.h2d_si_pend_td_np, self._sharding, is_cpu=ctx.is_cpu_dev)
            if ctx.h2d_si_pend_td_np is not None
            else self._si_zeros_bc_bool_d
        )

    ctx.h2d__si_td_d = _si_td_d
    if ctx.h2d_mode_c == "flat_selfplay_raw1":
        return h2d_mode_flat_selfplay_raw1(self, ctx)
    if ctx.h2d_mode_c == "flat_part_3opp":
        return h2d_mode_flat_part_3opp(self, ctx)
    if ctx.h2d_mode_c == "flat_part_3opp_multi":
        return h2d_mode_flat_part_3opp_multi(self, ctx)
    if ctx.h2d_mode_c == "flat_part":
        return h2d_mode_flat_part(self, ctx)
    if ctx.h2d_mode_c == "flat_part_multi":
        return h2d_mode_flat_part_multi(self, ctx)
    if ctx.h2d_mode_c == "full_league_ovf":
        return h2d_mode_full_league_ovf(self, ctx)
    if ctx.h2d_mode_c == "multi_slot_ovf":
        return h2d_mode_multi_slot_ovf(self, ctx)
    if ctx.h2d_mode_c == "multi_slot_league":
        return h2d_mode_multi_slot_league(self, ctx)
    if ctx.h2d_mode_c == "part":
        return h2d_mode_part(self, ctx)
    if ctx.h2d_mode_c == "full_league":
        return h2d_mode_full_league(self, ctx)
    ctx.h2d_a_ro_c = ctx.h2d_extra_c
    ctx.h2d_pkt_c = _put_raw_step(
        ctx.h2d_host_payload, self._sharding, dummy_belief_dev=ctx.dummy_belief_dev
    )
    if ctx.h2d_save_pkt:
        ctx.pkts_c[ctx.h2d_cohort_idx].append(ctx.h2d_pkt_c)
        ctx.pkt_kinds_c[ctx.h2d_cohort_idx].append(ctx.h2d_mode_c)
    if ctx.h2d_use_si_step:
        assert (
            self._rollout_step_w8_si is not None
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
        ) = self._rollout_step_w8_si(
            ctx.h2d_a_ro_c,
            ctx.h2d_pkt_c,
            ctx.rng_key,
            ctx.h2d_si_st_c,
            ctx.h2d__si_td_d(),
            ctx.h2d_si_ho_d,
        )
        self._si_state[ctx.h2d_cohort_idx] = ctx.h2d_next_si_st
        ctx.si_recs_c[ctx.h2d_cohort_idx].append(ctx.h2d_si_rec)
    else:
        ctx.rng_key, ctx.h2d_ch_local_d, ctx.h2d_old_lp_d, ctx.h2d_hero_d = self._rollout_step_w8(
            ctx.h2d_a_ro_c, ctx.h2d_pkt_c, ctx.rng_key
        )
    ctx.h2d_signal_and_prefetch(ctx.h2d_ch_local_d)
    ctx.ch_local_c[ctx.h2d_cohort_idx].append(ctx.h2d_ch_local_d)
    ctx.old_lp_c[ctx.h2d_cohort_idx].append(ctx.h2d_old_lp_d)
    ctx.hero_c[ctx.h2d_cohort_idx].append(ctx.h2d_hero_d)
    return ("legacy", ctx.h2d_ch_local_d, None)
