from __future__ import annotations

from typing import Any

import numpy as np

from ...model import ParamsDict
from .state import GenerationState


def configure_async_h2d(self, ctx: GenerationState) -> None:
    if ctx.can_use_1barrier_1opp_gen:
        if 0 not in ctx.opp_ro_gen_cache:
            ctx.opp_ro_gen_cache[0] = self._get_opp_ro_any(0, ctx.opp_list)
        ctx.opp0_inf_1barrier = self._get_opp_infer_any(0, ctx.opp_list)
    else:
        ctx.opp0_inf_1barrier = None
    ctx.h2d_exec = self._h2d_exec
    ctx.use_async_h2d = bool((ctx.C >= 2) and (ctx.h2d_exec is not None))
    ctx.pipe_exec = ctx.raw_h2d_exec if ctx.raw_h2d_exec is not None else ctx.h2d_exec
    ctx.use_roll_launch_gate = bool(
        ctx.use_async_h2d and (ctx.pipe_exec is not None) and (ctx.pipe_exec is not ctx.h2d_exec)
    )
    with self._roll_seq_cond:
        self._roll_submitted_seq = 0
        self._roll_launched_seq = 0
        self._roll_aborted = False

    def _signal_roll_launched(seq: int) -> None:
        if seq <= 0:
            return
        with self._roll_seq_cond:
            if seq > self._roll_launched_seq:
                self._roll_launched_seq = seq
                self._roll_seq_cond.notify_all()

    ctx._signal_roll_launched = _signal_roll_launched

    def _wait_roll_seq(req_seq: int) -> None:
        if (not ctx.use_roll_launch_gate) or (req_seq <= 0):
            return
        with self._roll_seq_cond:
            while (self._roll_launched_seq < req_seq) and (not self._roll_aborted):
                self._roll_seq_cond.wait()

    ctx._wait_roll_seq = _wait_roll_seq
    ctx.pending_fut = [None] * ctx.C
    ctx.pending_sync = [None] * ctx.C

    def _ensure_actor_ro() -> ParamsDict:

        if ctx.actor_ro is None:
            ctx.actor_ro = self._with_actor_ro(ctx.state.actor, cache_kind="actor")
        return ctx.actor_ro

    ctx._ensure_actor_ro = _ensure_actor_ro

    def _get_opp_ro_fast(slot_id: int) -> ParamsDict:
        cached_ro = ctx.opp_ro_gen_cache.get(slot_id)
        if cached_ro is not None:
            return cached_ro
        ro = self._get_opp_ro_any(slot_id, ctx.opp_list)
        ctx.opp_ro_gen_cache[slot_id] = ro
        return ro

    ctx._get_opp_ro_fast = _get_opp_ro_fast

    def _fallback_3opp_job(
        cohort_idx: int,
        t_pos: int,
        v_c: dict[str, Any],
        hero_tick: np.ndarray,
        is_frz: np.ndarray,
        seat_slot_tick: np.ndarray,
        opp_slots_tick: np.ndarray,
        comb_slot: np.ndarray,
        si_aux_box: list[np.ndarray | None] | None,
    ) -> tuple[str, Any, Any]:
        assert ctx.comb_all_host is not None
        hgm_list: list[np.ndarray] | None = [] if si_aux_box is not None else None
        packed_m = (
            ctx._try_pack_flat_part_multi_host(
                cohort_idx,
                is_frz,
                seat_slot_tick,
                opp_slots_tick,
                comb_slot,
                hero_gids_out=hgm_list,
            )
            if opp_slots_tick.size > 1
            else None
        )
        if packed_m is not None:
            if si_aux_box is not None and hgm_list:
                si_aux_box[0] = hgm_list[-1]
            flat_1, strag_host_m, s_dom = packed_m
            strag_res_m = tuple(
                (self._get_opp_infer_any(sk, ctx.opp_list), fs_arr, wo, ns)
                for sk, fs_arr, wo, ns in strag_host_m
            )
            return (
                "flat_part_multi",
                (flat_1, strag_res_m),
                (comb_slot, self._get_opp_infer_any(s_dom, ctx.opp_list)),
            )
        if opp_slots_tick.size > 1:
            if si_aux_box is not None:
                si_aux_box[0] = hero_tick.copy()
            slot_masks_h = tuple(
                (
                    ctx._get_opp_ro_fast(int(s_k)),
                    is_frz & (seat_slot_tick == s_k),
                )
                for s_k in opp_slots_tick
            )
            ctx.comb_all_host[cohort_idx, t_pos] = ctx.bc_ar
            return ("multi_slot_ovf", (v_c, slot_masks_h), ctx._ensure_actor_ro())
        opp_slot_i = (
            int(opp_slots_tick[0])
            if opp_slots_tick.size == 1
            else int(self._cohort_palette[cohort_idx][0])
        )
        ctx.comb_all_host[cohort_idx, t_pos] = ctx.bc_ar
        return (
            "full_league_ovf",
            (v_c, is_frz),
            (ctx._ensure_actor_ro(), ctx._get_opp_ro_fast(opp_slot_i)),
        )

    ctx._fallback_3opp_job = _fallback_3opp_job
