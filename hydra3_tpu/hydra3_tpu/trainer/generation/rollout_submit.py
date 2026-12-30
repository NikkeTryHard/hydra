from __future__ import annotations

import time
from typing import Any

import numpy as np

from ..exposure_helpers import _active_opp_slots_tick
from ..misc_helpers import _needs_actor_ema_sweep
from .state import GenerationState


def configure_rollout_submit(self, ctx: GenerationState) -> None:
    def _enqueue_h2d_dispatch(
        cohort_idx: int,
        job: tuple[str, Any, Any],
        si_meta_arg: tuple[np.ndarray | None, np.ndarray | None] | None,
    ) -> None:
        if ctx.use_async_h2d:
            assert ctx.h2d_exec is not None
            my_seq = self._roll_submitted_seq + 1
            ctx.pending_fut[cohort_idx] = ctx.h2d_exec.submit(
                ctx._h2d_and_dispatch, cohort_idx, job, si_meta_arg, my_seq
            )
            self._roll_submitted_seq = my_seq
        else:
            ctx.pending_sync[cohort_idx] = ctx._h2d_and_dispatch(cohort_idx, job, si_meta_arg, 0)

    ctx._enqueue_h2d_dispatch = _enqueue_h2d_dispatch

    def _submit_rollout_tick(
        cohort_idx: int,
        v_c: dict[str, Any] | None = None,
        *,
        prepacked: tuple[Any, ...] | None = None,
        pre_ev_trunc: int | None = None,
    ) -> None:
        """Prep cohort host buffers, enqueue async H2D+TPU first, then background raw-K stage."""

        if ctx.table_type_all_host is not None and ctx.table_type_cur_c is not None:
            ctx.table_type_all_host[cohort_idx, ctx.prep_tick_c[cohort_idx]] = ctx.table_type_cur_c[
                cohort_idx
            ]
        if v_c is None:
            v_c = ctx._get_views(cohort_idx)
        si_pend_td: np.ndarray | None = None
        si_aux_box: list[np.ndarray | None] | None = None
        if self._use_single_interv:
            if bool(np.any(self._si_pending_term_done[cohort_idx])):
                si_pend_td = self._si_pending_term_done[cohort_idx].copy()
                self._si_pending_term_done[cohort_idx].fill(False)
            si_aux_box = [None]
        if prepacked is not None:
            t_pk0 = time.perf_counter()
            pre_kind = prepacked[0]
            t_pos = ctx.prep_tick_c[cohort_idx]
            ctx.prep_tick_c[cohort_idx] = t_pos + 1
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
            assert ctx.comb_all_host is not None
            if pre_kind == "1opp":
                (
                    _pre_kind,
                    pre_bf16_u16,
                    pre_tail_u32,
                    pre_n_maj,
                    pre_overflow,
                    pre_maj_gids,
                    comb_next,
                    buf_slot,
                    k_slot,
                    p_idx,
                ) = prepacked
                assert self._seat_hero_mask is not None
                seat_raw = v_c["actor_seat"]
                seat_c = (
                    seat_raw if seat_raw.dtype == np.int32 else np.asarray(seat_raw, dtype=np.int32)
                )
                hero_tick = self._seat_hero_mask[cohort_idx][ctx.bc_ar, seat_c]
                ctx.hero_all_host[cohort_idx, t_pos] = hero_tick
                if not pre_overflow:
                    if si_aux_box is not None:
                        nm_s1 = int(pre_n_maj)
                        hg_s1 = np.full((self._b_hero,), ctx.Bc, dtype=np.int32)
                        if nm_s1 > 0:
                            hg_s1[:nm_s1] = pre_maj_gids[:nm_s1]
                        si_aux_box[0] = hg_s1
                    assert ctx.opp0_inf_1barrier is not None
                    job: tuple[str, Any, Any] = (
                        "flat_part",
                        (pre_bf16_u16.view(ctx.bf16_np_dtype), pre_tail_u32),
                        (comb_next, ctx.opp0_inf_1barrier),
                    )
                else:
                    ctx.comb_all_host[cohort_idx, t_pos] = ctx.bc_ar
                    job = (
                        "full_league_ovf",
                        (v_c, ~hero_tick),
                        (ctx._ensure_actor_ro(), ctx._get_opp_ro_fast(0)),
                    )
            else:
                (
                    _pre_kind,
                    pre_bf16_u16,
                    pre_tail_u32,
                    pre_counts4,
                    pre_overflow,
                    pre_b_slots,
                    pre_n_strag,
                    pre_gids0,
                    pre_bid_u8,
                    pre_seat_slot,
                    comb_next,
                    buf_slot,
                    k_slot,
                    p_idx,
                ) = prepacked
                hero_tick = pre_seat_slot == -1
                ctx.hero_all_host[cohort_idx, t_pos] = hero_tick
                b0_s, b1_s, b2_s = (
                    int(pre_b_slots[0]),
                    int(pre_b_slots[1]),
                    int(pre_b_slots[2]),
                )
                job_3_opt: tuple[str, Any, Any] | None = None
                if not pre_overflow:
                    if int(pre_n_strag) == 0:
                        if si_aux_box is not None:
                            c0_h = int(pre_counts4[0])
                            hg_3 = np.full((self._b_hero_3,), ctx.Bc, dtype=np.int32)
                            if c0_h > 0:
                                hg_3[:c0_h] = pre_gids0[:c0_h]
                            si_aux_box[0] = hg_3
                        opp3_inf = (
                            self._get_opp_infer_any(b0_s, ctx.opp_list),
                            self._get_opp_infer_any(b1_s, ctx.opp_list),
                            self._get_opp_infer_any(b2_s, ctx.opp_list),
                        )
                        job_3_opt = (
                            "flat_part_3opp",
                            (pre_bf16_u16.view(ctx.bf16_np_dtype), pre_tail_u32),
                            (comb_next, opp3_inf),
                        )
                    elif (
                        (ctx.strag_scatter_fn is not None)
                        and ctx.has_flat_eval_pack
                        and (self._b_strag > 0)
                    ):
                        base_end = self._b_hero_3 + sum(self._b_opp_3_caps)
                        tail_cap = self._flat_league_total_rows - base_end
                        strag_mask = pre_bid_u8 == 255
                        primary_slots: list[int] = []
                        for ps in (b0_s, b1_s, b2_s):
                            if ps not in primary_slots:
                                primary_slots.append(ps)
                        strag_items: list[tuple[int, np.ndarray]] = []
                        strag_tot = 0
                        strag_ok = True
                        for sk in primary_slots:
                            m_ex = strag_mask & (pre_seat_slot == sk)
                            cnt_ex = int(np.sum(m_ex))
                            if cnt_ex > 0:
                                if cnt_ex > self._b_strag:
                                    strag_ok = False
                                    break
                                strag_tot += cnt_ex
                                strag_items.append((sk, m_ex))
                        if strag_ok:
                            extra_strag: list[tuple[int, int, np.ndarray]] = []
                            for sk_np in np.unique(pre_seat_slot[strag_mask]).tolist():
                                sk = int(sk_np)
                                if sk in primary_slots:
                                    continue
                                m_ex = strag_mask & (pre_seat_slot == sk)
                                cnt_ex = int(np.sum(m_ex))
                                if cnt_ex > 0:
                                    if cnt_ex > self._b_strag:
                                        strag_ok = False
                                        break
                                    strag_tot += cnt_ex
                                    extra_strag.append((cnt_ex, sk, m_ex))
                            if strag_ok:
                                extra_strag.sort(key=lambda item: (item[0], item[1]), reverse=True)
                                for _cnt_ex, sk, m_ex in extra_strag:
                                    strag_items.append((sk, m_ex))
                        if strag_ok and strag_items and (strag_tot <= tail_cap):
                            write_off = base_end
                            copy_strag = len(strag_items) > 1
                            strag_host: list[tuple[int, np.ndarray, int, int]] = []
                            for sk, m_ex in strag_items:
                                flat_s, ns_k, _, ovf_s, s_gids, _, _ = (
                                    ctx.pool.pack_eval_step_flat_u32(
                                        cohort_idx, ctx.zeros_bc_bool, ~m_ex, self._b_strag, 0
                                    )
                                )
                                ns_i = int(ns_k)
                                if ovf_s or (write_off + ns_i) > self._flat_league_total_rows:
                                    strag_ok = False
                                    break
                                if ns_i > 0:
                                    comb_next[s_gids[:ns_i]] = ctx.ar_both[
                                        write_off : write_off + ns_i
                                    ]
                                flat_s_arr = np.array(flat_s, copy=True) if copy_strag else flat_s
                                strag_host.append((sk, flat_s_arr, write_off, ns_i))
                                write_off += ns_i
                            if strag_ok:
                                if si_aux_box is not None:
                                    c0_h = int(pre_counts4[0])
                                    hg_3 = np.full((self._b_hero_3,), ctx.Bc, dtype=np.int32)
                                    if c0_h > 0:
                                        hg_3[:c0_h] = pre_gids0[:c0_h]
                                    si_aux_box[0] = hg_3
                                opp3_inf = (
                                    self._get_opp_infer_any(b0_s, ctx.opp_list),
                                    self._get_opp_infer_any(b1_s, ctx.opp_list),
                                    self._get_opp_infer_any(b2_s, ctx.opp_list),
                                )
                                strag_res_3 = tuple(
                                    (self._get_opp_infer_any(sk, ctx.opp_list), fs_arr, wo, ns)
                                    for sk, fs_arr, wo, ns in strag_host
                                )
                                job_3_opt = (
                                    "flat_part_3opp_multi",
                                    (
                                        (pre_bf16_u16.view(ctx.bf16_np_dtype), pre_tail_u32),
                                        strag_res_3,
                                    ),
                                    (comb_next, opp3_inf),
                                )
                if job_3_opt is not None:
                    job = job_3_opt
                else:
                    is_frz = ~hero_tick
                    opp_slots_tick = _active_opp_slots_tick(
                        pre_seat_slot,
                        is_frz,
                        len(ctx.opp_list),
                        bool(self._evicted_straggler_pool),
                    )
                    job = ctx._fallback_3opp_job(
                        cohort_idx,
                        t_pos,
                        v_c,
                        hero_tick,
                        is_frz,
                        pre_seat_slot,
                        opp_slots_tick,
                        comb_next,
                        si_aux_box,
                    )
            ctx.stage_tick_c[cohort_idx] = t_pos + 1
            t_pk1 = time.perf_counter()
            ctx.t_roll_host_pack_cpp_s += t_pk1 - t_pk0
            si_meta_arg = (si_pend_td, si_aux_box[0]) if si_aux_box is not None else None
            ctx._enqueue_h2d_dispatch(cohort_idx, job, si_meta_arg)
            if k_slot == ctx.K_stage - 1:
                if ctx.can_split_raw_k:
                    bf16_u16, tail_u32 = ctx.pool.get_raw_k_split_u16_u32(
                        buf_slot, lean=ctx.can_lean_raw_k
                    )
                    ctx._dispatch_raw_h2d_slot_split(
                        cohort_idx, p_idx, bf16_u16.view(ctx.bf16_np_dtype), tail_u32
                    )
                else:
                    raw_u32 = ctx.pool.get_raw_k_flat_u32(buf_slot)
                    ctx._dispatch_raw_h2d_slot(cohort_idx, p_idx, raw_u32)
            ctx.t_roll_host_h2d_submit_s += time.perf_counter() - t_pk1
            return
        if ctx.use_cpp_fused_pack_stage:
            t_pos_st = ctx.stage_tick_c[cohort_idx]
            k_slot = t_pos_st % ctx.K_stage
            p_idx = t_pos_st // ctx.K_stage
            slot_bit = p_idx % ctx.n_raw_k_slots_per_c
            buf_slot = cohort_idx * ctx.n_raw_k_slots_per_c + slot_bit
            if k_slot == 0:
                ctx._wait_stage_slot_ready(cohort_idx, slot_bit)
            t_pk0 = time.perf_counter()
            job, cpp_staged = ctx._prep_rollout_host(
                cohort_idx,
                v_c,
                stage_buf_slot=buf_slot,
                stage_k_slot=k_slot,
                si_aux_box=si_aux_box,
                pre_ev_trunc=pre_ev_trunc,
            )
            if not cpp_staged:
                ctx.pool.stage_raw_tick(
                    cohort_idx, buf_slot, k_slot, ctx.K_stage, ctx.can_lean_raw_k
                )
            ctx.stage_tick_c[cohort_idx] = t_pos_st + 1
            t_pk1 = time.perf_counter()
            ctx.t_roll_host_pack_cpp_s += t_pk1 - t_pk0
            si_meta_arg = (si_pend_td, si_aux_box[0]) if si_aux_box is not None else None
            ctx._enqueue_h2d_dispatch(cohort_idx, job, si_meta_arg)
            if k_slot == ctx.K_stage - 1:
                if ctx.can_split_raw_k:
                    bf16_u16, tail_u32 = ctx.pool.get_raw_k_split_u16_u32(
                        buf_slot, lean=ctx.can_lean_raw_k
                    )
                    ctx._dispatch_raw_h2d_slot_split(
                        cohort_idx, p_idx, bf16_u16.view(ctx.bf16_np_dtype), tail_u32
                    )
                else:
                    raw_u32 = ctx.pool.get_raw_k_flat_u32(buf_slot)
                    ctx._dispatch_raw_h2d_slot(cohort_idx, p_idx, raw_u32)
            ctx.t_roll_host_h2d_submit_s += time.perf_counter() - t_pk1
            return
        t_pk0 = time.perf_counter()
        job, _ = ctx._prep_rollout_host(
            cohort_idx, v_c, si_aux_box=si_aux_box, pre_ev_trunc=pre_ev_trunc
        )
        t_pk1 = time.perf_counter()
        ctx.t_roll_host_pack_cpp_s += t_pk1 - t_pk0
        si_meta_arg = (si_pend_td, si_aux_box[0]) if si_aux_box is not None else None
        ctx._enqueue_h2d_dispatch(cohort_idx, job, si_meta_arg)
        ctx.t_roll_host_h2d_submit_s += time.perf_counter() - t_pk1
        if ctx.use_host_staged_groups:
            ctx._stage_raw_tick(cohort_idx, v_c)

    ctx._submit_rollout_tick = _submit_rollout_tick
    ctx.need_actor_ema = _needs_actor_ema_sweep(
        ctx.rl_cfg,
        has_opd=self._has_opd,
        sched_kl_ema_beta=float(ctx.sched["kl_ema_beta"]),
        critic_only=bool(ctx.sched["critic_only"]),
    )
    ctx.kl_ref_params = self._resolve_kl_ref_params(
        ctx.state, critic_only=bool(ctx.sched["critic_only"]), gen=ctx.gen
    )
    ctx.actor_ema_ro = self._with_actor_ro(ctx.kl_ref_params, cache_kind="actor_ema")
    ctx.privq_ema_ro = self._with_privq_ro(ctx.state.privq_ema)
    ctx.pipe_mode = ""
    ctx.pipe_slices = None
    if ctx.can_pipe_base:
        if ctx.use_host_staged_groups:
            if ctx.use_flat_raw_k and ctx.eff_raw_k_slices is not None:
                ctx.pipe_mode = "flat_split_bf16" if ctx.can_split_raw_k else "flat_u32"
                ctx.pipe_slices = ctx.eff_raw_k_slices
            else:
                ctx.pipe_mode = "raw_step_group"
        elif ctx.use_flat_rollout_selfplay and ctx.eff_raw1_slices is not None:
            ctx.pipe_mode = "raw1_selfplay"
            ctx.pipe_slices = ctx.eff_raw1_slices
    ctx.can_pipeline_sweeps = bool(ctx.pipe_mode)
    ctx.defer_pipe_actor_ema = bool(
        ctx.can_pipeline_sweeps
        and self._should_defer_actor_ema_compact(
            use_league=ctx.use_league, need_actor_ema=ctx.need_actor_ema
        )
    )
    ctx.pipe_actor_ema_on = bool(
        ctx.can_pipeline_sweeps and ctx.need_actor_ema and (not ctx.defer_pipe_actor_ema)
    )
    ctx.K_pipe = self._resolve_pipe_k(can_pipeline=ctx.can_pipeline_sweeps, pipe_mode=ctx.pipe_mode)
    ctx.B_pipe = ctx.K_pipe * ctx.Bc
    ctx.n_pipe_c = ctx.T // ctx.K_pipe if (ctx.T % ctx.K_pipe == 0) else 0
    ctx.n_pipe_total = ctx.C * ctx.n_pipe_c
    ctx.ones_bpipe_bool_d = self._get_ones_bool_d(ctx.B_pipe)
    ctx.use_donated_raw1_ring = bool(
        ctx.can_pipeline_sweeps
        and (ctx.pipe_mode == "raw1_selfplay")
        and (ctx.K_pipe == ctx.K)
        and (ctx.eff_raw1_slices is not None)
    )
    ctx.ring_state = []
    ctx.pack_store_raw1_k_fn = None
    ctx.grp_starts_d = []
