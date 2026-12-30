from __future__ import annotations

from typing import Any

import jax
import numpy as np

from ..exposure_helpers import _active_opp_slots_tick
from ..raw_unpack_split import _prefetch_d2h
from .h2d_dispatch import dispatch_h2d_body
from .state import GenerationState


def configure_rollout_dispatch(self, ctx: GenerationState) -> None:
    def _prep_rollout_host(
        cohort_idx: int,
        v_c: dict[str, Any],
        *,
        stage_buf_slot: int = -1,
        stage_k_slot: int = 0,
        si_aux_box: list[np.ndarray | None] | None = None,
        pre_ev_trunc: int | None = None,
    ) -> tuple[tuple[str, Any, Any], bool]:
        """Main-thread host prep & C++ WorkPool packing (ZERO H2D; optional fused raw-K stage)."""

        staged_flag = [False]
        t_pos = ctx.prep_tick_c[cohort_idx]
        ctx.prep_tick_c[cohort_idx] = t_pos + 1
        if self._use_multi_utility and (self._u4_seat_prof_id is not None):
            assert ctx.prof_seat_all_host is not None
            prof_c = self._u4_seat_prof_id[cohort_idx]
            ctx.prof_seat_all_host[cohort_idx, t_pos] = prof_c
            self._stamp_multi_utility_views(v_c, prof_c, stamp_priv=True)
        ctx.lc_all_host[cohort_idx, t_pos] = v_c["legal_counts"]
        if pre_ev_trunc is not None:
            ctx.cnt_ev_trunc += pre_ev_trunc
        elif ctx.has_event_lens:
            ev_l_cur = v_c["event_lens"]
            ctx.cnt_ev_trunc += int(
                np.count_nonzero(
                    (ev_l_cur if isinstance(ev_l_cur, np.ndarray) else np.asarray(ev_l_cur))
                    >= self._max_events
                )
            )
        if ctx.use_league:
            assert self._seat_hero_mask is not None and self._seat_opp_slot is not None
            seat_c = np.asarray(v_c["actor_seat"], dtype=np.int32)
            seat_slot_tick = self._seat_opp_slot[cohort_idx][ctx.bc_ar, seat_c]
            hero_tick = seat_slot_tick == -1
            is_frz = ~hero_tick
            ctx.hero_all_host[cohort_idx, t_pos] = hero_tick
            opp_slots_tick = _active_opp_slots_tick(
                seat_slot_tick,
                is_frz,
                len(ctx.opp_list),
                bool(self._evicted_straggler_pool),
            )
            use_3opp_here = (
                ctx.use_flat_rollout_league
                and ctx.has_3opp_rollout_fn
                and ((len(ctx.opp_list) >= 2) or (opp_slots_tick.size > 1))
            )
            if use_3opp_here:
                assert ctx.comb_all_host is not None
                comb_slot = ctx.comb_all_host[cohort_idx, t_pos]
                hg3_list: list[np.ndarray] | None = [] if si_aux_box is not None else None
                packed_3 = ctx._try_pack_flat_part_3opp_host(
                    cohort_idx,
                    is_frz,
                    seat_slot_tick,
                    opp_slots_tick,
                    comb_slot,
                    stage_buf_slot=stage_buf_slot,
                    stage_k_slot=stage_k_slot,
                    staged_flag=staged_flag,
                    hero_gids_out=hg3_list,
                )
                if packed_3 is not None:
                    if si_aux_box is not None and hg3_list:
                        si_aux_box[0] = hg3_list[-1]
                    flat_3_pay, strag_host_3, (b0_s, b1_s, b2_s) = packed_3
                    opp3_inf = (
                        self._get_opp_infer_any(b0_s, ctx.opp_list),
                        self._get_opp_infer_any(b1_s, ctx.opp_list),
                        self._get_opp_infer_any(b2_s, ctx.opp_list),
                    )
                    if strag_host_3:
                        strag_res_3 = tuple(
                            (self._get_opp_infer_any(sk, ctx.opp_list), fs_arr, wo, ns)
                            for sk, fs_arr, wo, ns in strag_host_3
                        )
                        return (
                            (
                                "flat_part_3opp_multi",
                                (flat_3_pay, strag_res_3),
                                (comb_slot, opp3_inf),
                            ),
                            staged_flag[0],
                        )
                    return (
                        ("flat_part_3opp", flat_3_pay, (comb_slot, opp3_inf)),
                        staged_flag[0],
                    )
                return (
                    ctx._fallback_3opp_job(
                        cohort_idx,
                        t_pos,
                        v_c,
                        hero_tick,
                        is_frz,
                        seat_slot_tick,
                        opp_slots_tick,
                        comb_slot,
                        si_aux_box,
                    ),
                    staged_flag[0],
                )
            if opp_slots_tick.size > 1:
                if ctx.use_flat_rollout_league:
                    assert ctx.comb_all_host is not None
                    comb_slot = ctx.comb_all_host[cohort_idx, t_pos]
                    hgm2_list: list[np.ndarray] | None = [] if si_aux_box is not None else None
                    packed_m = ctx._try_pack_flat_part_multi_host(
                        cohort_idx,
                        is_frz,
                        seat_slot_tick,
                        opp_slots_tick,
                        comb_slot,
                        hero_gids_out=hgm2_list,
                    )
                    if packed_m is not None:
                        if si_aux_box is not None and hgm2_list:
                            si_aux_box[0] = hgm2_list[-1]
                        flat_1, strag_host_m, s_dom = packed_m
                        strag_res_m = tuple(
                            (self._get_opp_infer_any(sk, ctx.opp_list), fs_arr, wo, ns)
                            for sk, fs_arr, wo, ns in strag_host_m
                        )
                        return (
                            (
                                "flat_part_multi",
                                (flat_1, strag_res_m),
                                (comb_slot, self._get_opp_infer_any(s_dom, ctx.opp_list)),
                            ),
                            False,
                        )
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
                    return (
                        ("multi_slot_ovf", (v_c, slot_masks_h), ctx._ensure_actor_ro()),
                        False,
                    )
                if si_aux_box is not None:
                    si_aux_box[0] = hero_tick.copy()
                slot_masks_h = tuple(
                    (
                        ctx._get_opp_ro_fast(int(s_k)),
                        is_frz & (seat_slot_tick == s_k),
                    )
                    for s_k in opp_slots_tick
                )
                return (
                    ("multi_slot_league", (v_c, is_frz, slot_masks_h), ctx._ensure_actor_ro()),
                    False,
                )
            opp_slot_i = (
                int(opp_slots_tick[0])
                if opp_slots_tick.size == 1
                else int(self._cohort_palette[cohort_idx][0])
            )
            if ctx.use_flat_rollout_league:
                assert ctx.comb_all_host is not None
                comb_slot = ctx.comb_all_host[cohort_idx, t_pos]
                if ctx.use_split_flat_1opp:
                    (
                        flat_bf16_u16,
                        flat_tail_u32,
                        n_maj_1,
                        _n_min,
                        overflow,
                        maj_gids_1,
                        _min_gids,
                    ) = ctx.pool.pack_and_stage_flat_split(
                        cohort_idx,
                        is_frz,
                        self._b_hero,
                        self._b_opp,
                        stage_buf_slot=stage_buf_slot,
                        stage_k_slot=stage_k_slot,
                        stage_k_steps=ctx.K_stage if stage_buf_slot >= 0 else 0,
                        skip_belief_targets=ctx.can_lean_raw_k if stage_buf_slot >= 0 else False,
                        comb_out=comb_slot,
                    )
                    did_stage_1 = stage_buf_slot >= 0
                    if not overflow:
                        if si_aux_box is not None:
                            nm_s1 = int(n_maj_1)
                            hg_s1 = np.full((self._b_hero,), ctx.Bc, dtype=np.int32)
                            if nm_s1 > 0:
                                hg_s1[:nm_s1] = maj_gids_1[:nm_s1]
                            si_aux_box[0] = hg_s1
                        return (
                            (
                                "flat_part",
                                (flat_bf16_u16.view(ctx.bf16_np_dtype), flat_tail_u32),
                                (comb_slot, self._get_opp_infer_any(opp_slot_i, ctx.opp_list)),
                            ),
                            did_stage_1,
                        )
                    ctx.comb_all_host[cohort_idx, t_pos] = ctx.bc_ar
                    return (
                        (
                            "full_league_ovf",
                            (v_c, is_frz),
                            (ctx._ensure_actor_ro(), ctx._get_opp_ro_fast(opp_slot_i)),
                        ),
                        did_stage_1,
                    )
                if ctx.use_cpp_fused_pack_stage:
                    flat_u32, n_maj_1, _n_min, overflow, maj_gids_1, _min_gids = (
                        ctx.pool.pack_and_stage_flat_u32(
                            cohort_idx,
                            is_frz,
                            self._b_hero,
                            self._b_opp,
                            stage_buf_slot=stage_buf_slot,
                            stage_k_slot=stage_k_slot,
                            stage_k_steps=ctx.K_stage if stage_buf_slot >= 0 else 0,
                            skip_belief_targets=(
                                ctx.can_lean_raw_k if stage_buf_slot >= 0 else False
                            ),
                            comb_out=comb_slot,
                        )
                    )
                    did_stage_1 = stage_buf_slot >= 0
                    if not overflow:
                        if si_aux_box is not None:
                            nm_f1 = int(n_maj_1)
                            hg_f1 = np.full((self._b_hero,), ctx.Bc, dtype=np.int32)
                            if nm_f1 > 0:
                                hg_f1[:nm_f1] = maj_gids_1[:nm_f1]
                            si_aux_box[0] = hg_f1
                        return (
                            (
                                "flat_part",
                                flat_u32,
                                (comb_slot, self._get_opp_infer_any(opp_slot_i, ctx.opp_list)),
                            ),
                            did_stage_1,
                        )
                    ctx.comb_all_host[cohort_idx, t_pos] = ctx.bc_ar
                    return (
                        (
                            "full_league_ovf",
                            (v_c, is_frz),
                            (ctx._ensure_actor_ro(), ctx._get_opp_ro_fast(opp_slot_i)),
                        ),
                        did_stage_1,
                    )
                flat_u32, n_maj, n_min, overflow, maj_gids, min_gids = (
                    ctx.pool.pack_rollout_step_flat_u32(
                        cohort_idx, is_frz, self._b_hero, self._b_opp
                    )
                )
                if not overflow:
                    nm_i = int(n_maj)
                    nn_i = int(n_min)
                    if nm_i > 0:
                        comb_slot[maj_gids[:nm_i]] = ctx.ar_maj[:nm_i]
                    if nn_i > 0:
                        comb_slot[min_gids[:nn_i]] = ctx.ar_min[:nn_i]
                    if si_aux_box is not None:
                        hg_p1 = np.full((self._b_hero,), ctx.Bc, dtype=np.int32)
                        if nm_i > 0:
                            hg_p1[:nm_i] = maj_gids[:nm_i]
                        si_aux_box[0] = hg_p1
                    return (
                        (
                            "flat_part",
                            flat_u32,
                            (comb_slot, self._get_opp_infer_any(opp_slot_i, ctx.opp_list)),
                        ),
                        False,
                    )
                ctx.comb_all_host[cohort_idx, t_pos] = ctx.bc_ar
                return (
                    (
                        "full_league_ovf",
                        (v_c, is_frz),
                        (ctx._ensure_actor_ro(), ctx._get_opp_ro_fast(opp_slot_i)),
                    ),
                    False,
                )
            if ctx.use_host_part_league:
                part = ctx.pool.pack_partitioned_step(cohort_idx, is_frz, self._b_hero, self._b_opp)
                if part["fits"]:
                    if si_aux_box is not None:
                        h_idx_p = np.flatnonzero(np.asarray(part["use_minor_u8"]) == 0)
                        hg_pt = np.full((self._b_hero,), ctx.Bc, dtype=np.int32)
                        if h_idx_p.size > 0:
                            inv_s_p = np.asarray(part["inv_slot"], dtype=np.int32)
                            hg_pt[inv_s_p[h_idx_p]] = h_idx_p.astype(np.int32)
                        si_aux_box[0] = hg_pt
                    return (
                        (
                            "part",
                            (part, v_c),
                            (ctx._ensure_actor_ro(), ctx._get_opp_ro_fast(opp_slot_i)),
                        ),
                        False,
                    )
                return (
                    (
                        "full_league",
                        (v_c, is_frz),
                        (ctx._ensure_actor_ro(), ctx._get_opp_ro_fast(opp_slot_i)),
                    ),
                    False,
                )
            return (
                (
                    "full_league",
                    (v_c, is_frz),
                    (ctx._ensure_actor_ro(), ctx._get_opp_ro_fast(opp_slot_i)),
                ),
                False,
            )
        ctx.hero_all_host[cohort_idx, t_pos] = True
        if ctx.use_flat_rollout_selfplay:
            if ctx.can_lean_raw1:
                if ctx.raw1_lean_seat_copy_c is not None:
                    dst_s, src_s = ctx.raw1_lean_seat_copy_c[cohort_idx]
                    np.copyto(dst_s, src_s)
                else:
                    r1_buf = v_c["raw1_u32"]
                    np.copyto(
                        r1_buf[ctx.lean_seat_start_raw1 : ctx.lean_end_raw1],
                        r1_buf[
                            ctx.orig_seat_start_raw1 : ctx.orig_seat_start_raw1 + ctx.seat_span_raw1
                        ],
                    )
            r1_pair = (
                ctx.raw1_host_views_c[cohort_idx]
                if ctx.raw1_host_views_c is not None
                else (
                    v_c["raw1_u32"][: ctx.s_tail_raw1].view(ctx.bf16_np_dtype),
                    v_c["raw1_u32"][ctx.s_tail_raw1 : ctx.lean_end_raw1],
                )
            )
            return (("flat_selfplay_raw1", r1_pair, None), False)
        return (("selfplay", v_c, ctx._ensure_actor_ro()), False)

    ctx._prep_rollout_host = _prep_rollout_host

    def _h2d_and_dispatch_body(cohort_idx, job, si_meta, signal_and_prefetch):
        return dispatch_h2d_body(self, ctx, cohort_idx, job, si_meta, signal_and_prefetch)

    ctx._h2d_and_dispatch_body = _h2d_and_dispatch_body

    def _h2d_and_dispatch(
        cohort_idx: int,
        job: tuple[str, Any, Any],
        si_meta: tuple[np.ndarray | None, np.ndarray | None] | None = None,
        roll_seq: int = 0,
    ) -> tuple[str, jax.Array, np.ndarray | None]:
        """Run cohort H2D DMA + TPU rollout dispatch + async D2H prefetch on `_h2d_exec`.

        Runs FIFO on the single-worker `_h2d_exec` thread (overlapped with the OTHER cohort's
        C++ `pool.step_and_encode` on main thread) so `rng_key` evolution and rollout tensors
        stay 100% bit-exact while eliminating serial host-to-device H2D stalls.
        Signals `_roll_launched_seq` immediately after `rollout_step` Pjit returns (strictly
        before `_prefetch_d2h`) and in `finally:` so `_raw_h2d_exec` can never cut in line
        ahead of rollout or deadlock on exception.
        """
        seq_signaled = False

        def _signal_and_prefetch(arr: jax.Array) -> None:
            nonlocal seq_signaled
            if roll_seq > 0 and (not seq_signaled):
                seq_signaled = True
                ctx._signal_roll_launched(roll_seq)
            _prefetch_d2h(arr)

        try:
            return ctx._h2d_and_dispatch_body(cohort_idx, job, si_meta, _signal_and_prefetch)
        finally:
            if roll_seq > 0 and (not seq_signaled):
                ctx._signal_roll_launched(roll_seq)

    ctx._h2d_and_dispatch = _h2d_and_dispatch
