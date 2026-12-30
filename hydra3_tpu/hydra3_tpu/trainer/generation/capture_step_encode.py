from __future__ import annotations

import time

import numpy as np

from ..init_state import _get_desc_bk_np, _get_tok_pad128_u16
from .state import GenerationState


def capture_step_encode(self, ctx: GenerationState) -> None:
    if ctx.can_pipeline_sweeps and ((ctx.cap_t_loc % ctx.K_pipe) == (ctx.K_pipe - 1)):
        ctx.cap_g_done = ctx.cap_t_loc // ctx.K_pipe
        ctx.cap_prof_grp_np = (
            ctx.prof_seat_all_host[
                ctx.cap_cohort_idx,
                ctx.cap_g_done * ctx.K_pipe : (ctx.cap_g_done + 1) * ctx.K_pipe,
            ].reshape(ctx.B_pipe, 4)
            if (self._use_multi_utility and ctx.prof_seat_all_host is not None)
            else None
        )
        if ctx.use_donated_raw1_ring:
            ctx.cap_g_lo = ctx.cap_g_done * ctx.K_pipe
            ctx.cap_g_hi = ctx.cap_g_lo + ctx.K_pipe
            ctx.cap_bf_k = tuple(ctx.raw1_bf16_c[ctx.cap_cohort_idx][ctx.cap_g_lo : ctx.cap_g_hi])
            ctx.cap_tail_k = tuple(ctx.raw1_tail_c[ctx.cap_cohort_idx][ctx.cap_g_lo : ctx.cap_g_hi])
            ctx.cap_ch_k = tuple(ctx.ch_local_c[ctx.cap_cohort_idx][ctx.cap_g_lo : ctx.cap_g_hi])
            ctx.cap_old_k = tuple(ctx.old_lp_c[ctx.cap_cohort_idx][ctx.cap_g_lo : ctx.cap_g_hi])
            for _omp_loop_17 in range(ctx.cap_g_lo, ctx.cap_g_hi):
                ctx.cap__rj = _omp_loop_17
                ctx.raw1_bf16_c[ctx.cap_cohort_idx][ctx.cap__rj] = None
                ctx.raw1_tail_c[ctx.cap_cohort_idx][ctx.cap__rj] = None
                ctx.ch_local_c[ctx.cap_cohort_idx][ctx.cap__rj] = None
                ctx.old_lp_c[ctx.cap_cohort_idx][ctx.cap__rj] = None
            ctx.pipe_pending_q.append(
                (
                    "pack_and_pipe",
                    ctx.cap_cohort_idx,
                    ctx.cap_g_done,
                    (ctx.cap_bf_k, ctx.cap_tail_k, ctx.cap_ch_k, ctx.cap_old_k),
                    ctx.cap_prof_grp_np,
                    None,
                    None,
                )
            )
        else:
            if ctx.pipe_mode == "flat_split_bf16":
                ctx.cap_h2d_f = ctx.raw_h2d_fut_by_p[ctx.cap_cohort_idx][ctx.cap_g_done]
                ctx.cap_grp_payload = (
                    ctx.cap_h2d_f
                    if ctx.cap_h2d_f is not None
                    else (
                        ctx.raw_groups_bf16_c[ctx.cap_cohort_idx][ctx.cap_g_done],
                        ctx.raw_groups_tail_c[ctx.cap_cohort_idx][ctx.cap_g_done],
                    )
                )
            elif ctx.pipe_mode == "flat_u32":
                ctx.cap_h2d_f = ctx.raw_h2d_fut_by_p[ctx.cap_cohort_idx][ctx.cap_g_done]
                ctx.cap_grp_payload = (
                    ctx.cap_h2d_f
                    if ctx.cap_h2d_f is not None
                    else ctx.raw_groups_flat_c[ctx.cap_cohort_idx][ctx.cap_g_done]
                )
            elif ctx.pipe_mode == "raw_step_group":
                ctx.cap_grp_payload = ctx.raw_groups_c[ctx.cap_cohort_idx][ctx.cap_g_done]
            else:
                ctx.cap_g_lo = ctx.cap_g_done * ctx.K_pipe
                ctx.cap_grp_payload = (
                    tuple(
                        ctx.raw1_bf16_c[ctx.cap_cohort_idx][
                            ctx.cap_g_lo : ctx.cap_g_lo + ctx.K_pipe
                        ]
                    ),
                    tuple(
                        ctx.raw1_tail_c[ctx.cap_cohort_idx][
                            ctx.cap_g_lo : ctx.cap_g_lo + ctx.K_pipe
                        ]
                    ),
                )
            ctx.pipe_pending_q.append(
                (
                    "privq",
                    ctx.cap_cohort_idx,
                    ctx.cap_g_done,
                    ctx.cap_grp_payload,
                    ctx.cap_prof_grp_np,
                    ctx.cap_lp_chunk_cur,
                    ctx.cap_cs_chunk_cur,
                )
            )
            if ctx.pipe_actor_ema_on:
                ctx.cap_hero_grp_np = (
                    ctx.hero_all_host[
                        ctx.cap_cohort_idx,
                        ctx.cap_g_done * ctx.K_pipe : (ctx.cap_g_done + 1) * ctx.K_pipe,
                    ].reshape(ctx.B_pipe)
                    if ctx.use_league
                    else None
                )
                ctx.pipe_pending_q.append(
                    (
                        "actor_ema",
                        ctx.cap_cohort_idx,
                        ctx.cap_g_done,
                        ctx.cap_grp_payload,
                        ctx.cap_hero_grp_np,
                        None,
                        None,
                    )
                )
    if ctx.do_opd_hybrid and (len(ctx.opd_captured_roots) < ctx.opd_cap_budget):
        ctx.cap_gt_cur = ctx.cap_cohort_idx * ctx.T + ctx.cap_t_loc
        if (ctx.cap_gt_cur % ctx.opd_wave_stride) == ctx.opd_wave_phase:
            ctx.cap_lc_cur = np.asarray(ctx.cap_v_cur["legal_counts"], dtype=np.int32)
            ctx.cap_opd_hero_m = (
                ctx.cap_pre_is_hero_step if ctx.cap_pre_is_hero_step is not None else True
            )
            ctx.cap_cand_g = np.flatnonzero((ctx.cap_lc_cur >= 2) & ctx.cap_opd_hero_m)
            if ctx.cap_cand_g.size > 0:
                ctx.cap_take_n = min(
                    ctx.opd_per_wave,
                    ctx.opd_cap_budget - len(ctx.opd_captured_roots),
                    int(ctx.cap_cand_g.size),
                )
                if ctx.cap_cand_g.size > ctx.cap_take_n:
                    ctx.cap_pick_g = self._opd_rng.choice(
                        ctx.cap_cand_g, size=ctx.cap_take_n, replace=False
                    )
                else:
                    ctx.cap_pick_g = ctx.cap_cand_g
                ctx.cap_tok_v = _get_tok_pad128_u16(ctx.cap_v_cur)
                ctx.cap_ev_v = ctx.cap_v_cur["events_u32"]
                ctx.cap_el_v = np.asarray(ctx.cap_v_cur["event_lens"], dtype=np.int32)
                ctx.cap_db_v = _get_desc_bk_np(ctx.cap_v_cur)
                ctx.cap_aid_v = (
                    np.asarray(ctx.cap_v_cur["cand_action_id_bk"], dtype=np.int32)
                    if ctx.has_cand_action_id_bk
                    else (ctx.cap_db_v[:, :, 0].astype(np.int32) & 0xFF)
                )
                ctx.cap_tok_ext_v = ctx.cap_v_cur["tok_ext_u16"] if ctx.has_tok_ext_v0 else None
                ctx.cap_cf_v = ctx.cap_v_cur["cand_feat_u16"] if ctx.has_cand_feat_v0 else None
                ctx.cap_grp_i = ctx.cap_gt_cur // ctx.K
                ctx.cap_row_off = (ctx.cap_gt_cur % ctx.K) * ctx.Bc
                for _omp_loop_18 in ctx.cap_pick_g:
                    ctx.cap_gi_lane = _omp_loop_18
                    ctx.cap_gl = int(ctx.cap_gi_lane)
                    ctx.cap_root_rec = (
                        int(ctx.cap_grp_i),
                        int(ctx.cap_row_off + ctx.cap_gl),
                        bytes(ctx.pool.get_state_bytes(ctx.cap_cohort_idx, ctx.cap_gl)),
                        ctx.cap_tok_v[ctx.cap_gl].copy(),
                        ctx.cap_ev_v[ctx.cap_gl].copy(),
                        int(ctx.cap_el_v[ctx.cap_gl]),
                        ctx.cap_db_v[ctx.cap_gl].copy(),
                        int(ctx.cap_lc_cur[ctx.cap_gl]),
                        ctx.cap_aid_v[ctx.cap_gl].copy(),
                    )
                    if ctx.cap_tok_ext_v is not None:
                        ctx.cap_root_rec = ctx.cap_root_rec + (
                            ctx.cap_tok_ext_v[ctx.cap_gl].copy(),
                            ctx.cap_cf_v[ctx.cap_gl].copy() if ctx.cap_cf_v is not None else None,
                        )
                    ctx.opd_captured_roots.append(ctx.cap_root_rec)
    if ctx.outs_riichi_decl4 is not None:
        assert ctx.cap_act_arr is not None
        ctx.cap_pre_seat_rii = (
            ctx.cap_pre_actor_seat_step
            if ctx.cap_pre_actor_seat_step is not None
            else (
                (ctx.cap_actor_seat_cur & 3)
                if ctx.cap_actor_seat_cur is not None
                else np.zeros((ctx.Bc,), dtype=np.int32)
            )
        )
        ctx.cap_lc_v_cur = ctx.cap_v_cur["legal_counts"]
        ctx.cap_pre_rii_act = (
            (ctx.cap_act_arr == 72) | ((ctx.cap_act_arr >= 87) & (ctx.cap_act_arr <= 124))
        ) & (ctx.cap_lc_v_cur > 0)
    else:
        ctx.cap_pre_seat_rii = None
        ctx.cap_pre_rii_act = None
    ctx._join_tv_capture_cohort(ctx.cap_cohort_idx)
    ctx.cap_prepacked_next = None
    if ctx.cap_use_1barrier_1opp_tick:
        ctx.cap_t_pos_next = ctx.stage_tick_c[ctx.cap_cohort_idx]
        ctx.cap_next_k_slot = ctx.cap_t_pos_next % ctx.K_stage
        ctx.cap_next_p_idx = ctx.cap_t_pos_next // ctx.K_stage
        ctx.cap_next_slot_bit = ctx.cap_next_p_idx % ctx.n_raw_k_slots_per_c
        ctx.cap_next_buf_slot = ctx.cap_cohort_idx * ctx.n_raw_k_slots_per_c + ctx.cap_next_slot_bit
        if ctx.cap_next_k_slot == 0:
            ctx._wait_stage_slot_ready(ctx.cap_cohort_idx, ctx.cap_next_slot_bit)
        assert ctx.comb_all_host is not None
        assert self._seat_minor_u8 is not None and self._seat_repl_minor_u8 is not None
        ctx.cap_comb_next = ctx.comb_all_host[ctx.cap_cohort_idx, ctx.cap_t_pos_next]
        ctx.cap_ch_in = (
            ctx.cap_ch_local_np
            if (ctx.cap_ch_local_np.dtype == np.int32 and ctx.cap_ch_local_np.flags.c_contiguous)
            else np.ascontiguousarray(ctx.cap_ch_local_np, dtype=np.int32)
        )
        ctx.cap_t_st0 = time.perf_counter()
        (
            _,
            ctx.cap_pre_bf16_u16,
            ctx.cap_pre_tail_u32,
            ctx.cap_pre_n_maj,
            _,
            ctx.cap_pre_overflow,
            ctx.cap_pre_maj_gids,
            _,
        ) = ctx.pool.step_encode_and_pack_flat_split(
            ctx.cap_cohort_idx,
            ctx.cap_ch_in,
            self._b_hero,
            self._b_opp,
            seat_is_minor=self._seat_minor_u8[ctx.cap_cohort_idx],
            encode_priv=True,
            auto_reset=True,
            skip_compact=ctx.use_skip_compact_rollout,
            stop_at_kyoku=False,
            compute_aivat=True,
            encode_belief=ctx.step_encode_belief,
            stage_buf_slot=ctx.cap_next_buf_slot,
            stage_k_slot=ctx.cap_next_k_slot,
            stage_k_steps=ctx.K_stage,
            skip_belief_targets=ctx.can_lean_raw_k,
            comb_out=ctx.cap_comb_next,
            ch_local_input=True,
            replacement_seat_is_minor=self._seat_repl_minor_u8[ctx.cap_cohort_idx],
            hero_seat_mask=ctx.cap_hm_pre_step,
        )
        ctx.t_roll_host_step_cpp_s += time.perf_counter() - ctx.cap_t_st0
        ctx.used_1barrier_this_gen = True
        ctx.cap_prepacked_next = (
            "1opp",
            ctx.cap_pre_bf16_u16,
            ctx.cap_pre_tail_u32,
            ctx.cap_pre_n_maj,
            ctx.cap_pre_overflow,
            ctx.cap_pre_maj_gids,
            ctx.cap_comb_next,
            ctx.cap_next_buf_slot,
            ctx.cap_next_k_slot,
            ctx.cap_next_p_idx,
        )
    elif ctx.cap_use_1barrier_3opp_tick:
        ctx.cap_t_pos_next = ctx.stage_tick_c[ctx.cap_cohort_idx]
        ctx.cap_next_k_slot = ctx.cap_t_pos_next % ctx.K_stage
        ctx.cap_next_p_idx = ctx.cap_t_pos_next // ctx.K_stage
        ctx.cap_next_slot_bit = ctx.cap_next_p_idx % ctx.n_raw_k_slots_per_c
        ctx.cap_next_buf_slot = ctx.cap_cohort_idx * ctx.n_raw_k_slots_per_c + ctx.cap_next_slot_bit
        if ctx.cap_next_k_slot == 0:
            ctx._wait_stage_slot_ready(ctx.cap_cohort_idx, ctx.cap_next_slot_bit)
        assert ctx.comb_all_host is not None
        assert self._seat_opp_slot is not None and self._seat_repl_opp_slot is not None
        assert ctx.pre_bucket_id_u8_scratch is not None
        assert ctx.pre_seat_slot_i32_scratch is not None
        ctx.cap_comb_next = ctx.comb_all_host[ctx.cap_cohort_idx, ctx.cap_t_pos_next]
        ctx.cap_ch_in = (
            ctx.cap_ch_local_np
            if (ctx.cap_ch_local_np.dtype == np.int32 and ctx.cap_ch_local_np.flags.c_contiguous)
            else np.ascontiguousarray(ctx.cap_ch_local_np, dtype=np.int32)
        )
        ctx.cap_t_st0 = time.perf_counter()
        (
            _,
            ctx.cap_pre_bf16_u16,
            ctx.cap_pre_tail_u32,
            ctx.cap_pre_counts4,
            ctx.cap_pre_overflow,
            ctx.cap_pre_b_slots,
            ctx.cap_pre_n_strag,
            ctx.cap_pre_gids0,
            _,
            _,
            _,
        ) = ctx.pool.step_encode_and_pack_flat_3opp_split(
            ctx.cap_cohort_idx,
            ctx.cap_ch_in,
            self._b_hero_3,
            self._b_opp_3_caps[0],
            self._b_opp_3_caps[1],
            self._b_opp_3_caps[2],
            seat_opp_slot=self._seat_opp_slot[ctx.cap_cohort_idx],
            default_palette=self._cohort_palette[ctx.cap_cohort_idx],
            encode_priv=True,
            auto_reset=True,
            skip_compact=ctx.use_skip_compact_rollout,
            stop_at_kyoku=False,
            compute_aivat=True,
            encode_belief=ctx.step_encode_belief,
            stage_buf_slot=ctx.cap_next_buf_slot,
            stage_k_slot=ctx.cap_next_k_slot,
            stage_k_steps=ctx.K_stage,
            skip_belief_targets=ctx.can_lean_raw_k,
            comb_out=ctx.cap_comb_next,
            ch_local_input=True,
            replacement_seat_opp_slot=self._seat_repl_opp_slot[ctx.cap_cohort_idx],
            hero_seat_mask=ctx.cap_hm_pre_step,
            out_bucket_id_u8=ctx.pre_bucket_id_u8_scratch,
            out_seat_slot_i32=ctx.pre_seat_slot_i32_scratch,
        )
        ctx.t_roll_host_step_cpp_s += time.perf_counter() - ctx.cap_t_st0
        ctx.used_1barrier_this_gen = True
        ctx.used_1barrier_3opp_this_gen = True
        ctx.cap_prepacked_next = (
            "3opp",
            ctx.cap_pre_bf16_u16,
            ctx.cap_pre_tail_u32,
            ctx.cap_pre_counts4,
            ctx.cap_pre_overflow,
            ctx.cap_pre_b_slots,
            ctx.cap_pre_n_strag,
            ctx.cap_pre_gids0,
            ctx.pre_bucket_id_u8_scratch,
            ctx.pre_seat_slot_i32_scratch,
            ctx.cap_comb_next,
            ctx.cap_next_buf_slot,
            ctx.cap_next_k_slot,
            ctx.cap_next_p_idx,
        )
    else:
        assert ctx.cap_act_arr is not None
        ctx.cap_t_st0 = time.perf_counter()
        if ctx.use_skip_compact_rollout:
            ctx.pool.step_and_encode(
                ctx.cap_cohort_idx,
                ctx.cap_act_arr,
                True,
                True,
                skip_compact=True,
                **ctx.step_belief_kw,
            )
        else:
            ctx.pool.step_and_encode(
                ctx.cap_cohort_idx, ctx.cap_act_arr, True, True, **ctx.step_belief_kw
            )
        ctx.t_roll_host_step_cpp_s += time.perf_counter() - ctx.cap_t_st0
    ctx.cap_v_next = ctx._get_views(ctx.cap_cohort_idx)
    ctx.out_tick_c[ctx.cap_cohort_idx] = ctx.cap_t_loc + 1
    ctx.cap_td_np = ctx.outs_td[ctx.cap_cohort_idx, ctx.cap_t_loc]
    ctx.cap_kd_np = ctx.outs_kd[ctx.cap_cohort_idx, ctx.cap_t_loc]
    ctx.cap_rk4_np = ctx.outs_rk4[ctx.cap_cohort_idx, ctx.cap_t_loc]
    ctx.cap_ds4_np = ctx.outs_ds4[ctx.cap_cohort_idx, ctx.cap_t_loc]
    np.copyto(ctx.cap_ds4_np, ctx.cap_v_next["ds4_pts"], casting="unsafe")
    ctx.cap_step_ev_trunc = None
    ctx.cap_st_ext_list = None
