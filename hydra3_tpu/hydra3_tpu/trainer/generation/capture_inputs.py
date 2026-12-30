from __future__ import annotations

import time

import numpy as np

from ..init_state import _extract_call_riichi_opp
from .capture_finalize import capture_step_finalize
from .capture_outcomes import capture_step_outcomes
from .capture_step_encode import capture_step_encode
from .state import GenerationState


def capture_step_entry(self, ctx: GenerationState, cohort_idx, ch_local_np, tick_tc) -> None:
    """Run the four per-tick capture stages in order on one cohort."""
    ctx.cap_cohort_idx = cohort_idx
    ctx.cap_ch_local_np = ch_local_np
    ctx.cap_tick_tc = tick_tc
    capture_step_inputs(self, ctx)
    capture_step_encode(self, ctx)
    capture_step_outcomes(self, ctx)
    capture_step_finalize(self, ctx)


def capture_step_inputs(self, ctx: GenerationState) -> None:

    ctx.cap_v_cur = ctx._get_views(ctx.cap_cohort_idx)
    ctx.cap_is_last_tick = (ctx.cap_tick_tc is not None) and (ctx.cap_tick_tc[0] == ctx.T - 1)
    ctx.cap_use_1barrier_1opp_tick = bool(
        ctx.can_use_1barrier_1opp_gen and (not ctx.cap_is_last_tick)
    )
    ctx.cap_use_1barrier_3opp_tick = bool(
        ctx.can_use_1barrier_3opp_gen and (not ctx.cap_is_last_tick)
    )
    ctx.cap_use_1barrier_tick = ctx.cap_use_1barrier_1opp_tick or ctx.cap_use_1barrier_3opp_tick
    if ctx.has_actor_seat:
        ctx.cap_seat_raw_cur = ctx.cap_v_cur["actor_seat"]
        ctx.cap_actor_seat_cur = (
            ctx.cap_seat_raw_cur
            if ctx.cap_seat_raw_cur.dtype == np.int32
            else np.asarray(ctx.cap_seat_raw_cur, dtype=np.int32)
        )
    else:
        ctx.cap_actor_seat_cur = None
    ctx.cap_hm_pre_step = (
        self._seat_hero_mask[ctx.cap_cohort_idx]
        if (ctx.use_league and self._seat_hero_mask is not None)
        else None
    )
    ctx.cap_pre_actor_seat_step = (
        (ctx.cap_actor_seat_cur & 3)
        if (ctx.cap_hm_pre_step is not None and ctx.cap_actor_seat_cur is not None)
        else None
    )
    ctx.cap_pre_is_hero_step = (
        ctx.cap_hm_pre_step[ctx.bc_ar, ctx.cap_pre_actor_seat_step]
        if (ctx.cap_hm_pre_step is not None and ctx.cap_pre_actor_seat_step is not None)
        else None
    )
    if self._tv_ring is not None and ctx.use_cpp_tv_uniform_into:
        ctx.cap_t_tv0 = time.perf_counter()
        ctx.cap_tv_hero_mask = ctx.cap_pre_is_hero_step
        ctx.cap_tv_prof_c = (
            self._u4_seat_prof_id[ctx.cap_cohort_idx]
            if (self._use_multi_utility and self._u4_seat_prof_id is not None)
            else None
        )
        ctx.cap_tv_mu_tbl = (
            self._mu_u4_table_np
            if (self._use_multi_utility and self._mu_u4_table_np is not None)
            else None
        )
        if self._tv_worker is not None:
            ctx.tv_cap_fut_c[ctx.cap_cohort_idx] = self._tv_ring.submit_capture_uniform_cpp_into(
                self._tv_worker,
                ctx.pool,
                ctx.cap_cohort_idx,
                ctx.cap_ch_local_np,
                hero_mask=ctx.cap_tv_hero_mask,
                u4_seat_prof_c=ctx.cap_tv_prof_c,
                mu_u4_table=ctx.cap_tv_mu_tbl,
            )
        else:
            self._tv_ring.capture_uniform_cpp_into(
                ctx.pool,
                ctx.cap_cohort_idx,
                ctx.cap_ch_local_np,
                hero_mask=ctx.cap_tv_hero_mask,
                u4_seat_prof_c=ctx.cap_tv_prof_c,
                mu_u4_table=ctx.cap_tv_mu_tbl,
            )
        ctx.t_roll_host_tv_s += time.perf_counter() - ctx.cap_t_tv0
    ctx.cap_need_act_arr = bool(
        (not ctx.cap_use_1barrier_tick)
        or (ctx.cap_tick_tc is not None and ctx.cap_tick_tc in ctx.fork_sel_map)
        or (ctx.outs_riichi_decl4 is not None)
    )
    ctx.cap_act_arr = None
    if ctx.cap_need_act_arr:
        if ctx.has_cand_action_id_bk:
            ctx.cap_aid_bk = ctx.cap_v_cur["cand_action_id_bk"]
            ctx.cap_act_raw = ctx.cap_aid_bk[ctx.bc_ar, ctx.cap_ch_local_np]
            ctx.cap_act_arr = (
                ctx.cap_act_raw
                if ctx.cap_act_raw.dtype == np.int32
                else np.asarray(ctx.cap_act_raw, dtype=np.int32)
            )
        else:
            ctx.cap_flat_ch = (
                np.asarray(ctx.cap_v_cur["cand_offsets"], dtype=np.int32) + ctx.cap_ch_local_np
            )
            ctx.cap_act_arr = ctx.cap_v_cur["cand_action_id"][ctx.cap_flat_ch].astype(np.int32)
    if ctx.cap_tick_tc is not None and ctx.cap_tick_tc in ctx.fork_sel_map:
        assert ctx.cap_act_arr is not None
        ctx.cap_d_off_or_w, ctx.cap_sel_i = ctx.fork_sel_map[ctx.cap_tick_tc]
        if ctx.use_asi_ppi:
            ctx.asi_exec_act[ctx.cap_d_off_or_w : ctx.cap_d_off_or_w + ctx.cap_sel_i.size] = (
                ctx.cap_act_arr[ctx.cap_sel_i]
            )
        else:
            ctx.cap_d_off = ctx.cap_d_off_or_w * ctx.fork_n_per_wave
            ctx.fork_ref_action_ids[ctx.cap_d_off : ctx.cap_d_off + ctx.cap_sel_i.size] = (
                ctx.cap_act_arr[ctx.cap_sel_i]
            )
    if self._tv_ring is not None and (not ctx.use_cpp_tv_uniform_into):
        ctx.cap_t_tv0 = time.perf_counter()
        ctx.cap_tv_hero_mask = ctx.cap_pre_is_hero_step
        if self._tv_ring.uniform_train:
            ctx.cap_tv_idx = self._tv_ring.select_capture_indices(
                ctx.cap_cohort_idx,
                ctx.cap_v_cur["legal_counts"],
                ctx.cap_v_cur["legal_counts"],
                ctx.cap_v_cur["legal_counts"],
                hero_mask=ctx.cap_tv_hero_mask,
            )
        elif ctx.has_cpp_tv_select:
            ctx.cap_tv_seed = int(self._tv_ring.rng.integers(0, (1 << 63) - 1))
            ctx.cap_tv_idx = ctx.pool.select_tv_capture(
                ctx.cap_cohort_idx,
                self._tv_ring.c_tv,
                self._tv_ring.p_calib,
                self._tv_ring.crn_group,
                self._tv_ring.L,
                ctx.cap_tv_seed,
                ctx.cap_tv_hero_mask,
            )
        else:
            ctx.cap_tv_w_c = ctx.cap_v_cur.get("tv_weight_f32")
            if ctx.cap_tv_w_c is not None:
                ctx.cap_tv_idx = self._tv_ring.select_capture_indices(
                    ctx.cap_cohort_idx,
                    ctx.cap_v_cur["legal_counts"],
                    ctx.cap_tv_w_c,
                    ctx.cap_tv_w_c,
                    hero_mask=ctx.cap_tv_hero_mask,
                    tv_weight=ctx.cap_tv_w_c,
                )
            else:
                ctx.cap_pre_call_opp, ctx.cap_pre_riichi_opp = _extract_call_riichi_opp(
                    ctx.cap_v_cur, ctx.Bc
                )
                ctx.cap_tok_meta_v = (
                    ctx.cap_v_cur.get("tok_meta_u16") if self._packed_tok_pub else None
                )
                ctx.cap_tok_pub_v = (
                    None if ctx.cap_tok_meta_v is not None else ctx.cap_v_cur.get("tok_pub_u16")
                )
                if ctx.cap_tok_meta_v is not None:
                    ctx.cap_tv_win_legal = ctx.cap_tok_meta_v[:, 0, 56] != 0
                    ctx.cap_tv_opp_threat = (
                        (ctx.cap_tok_meta_v[:, 1:4, 26] != 0)
                        | (ctx.cap_tok_meta_v[:, 1:4, 33] >= 0x3F00)
                    ).any(axis=1)
                    ctx.cap_tv_cb_or_still4th = (
                        (
                            (
                                np.asarray(ctx.cap_tok_meta_v[:, 4, 114], dtype=np.uint32)
                                << np.uint32(16)
                            ).view(np.float32)
                            > 0.5
                        )
                        | (
                            (
                                np.asarray(ctx.cap_tok_meta_v[:, 4, 116], dtype=np.uint32)
                                << np.uint32(16)
                            ).view(np.float32)
                            > 0.5
                        )
                        if ctx.cap_tok_meta_v.shape[-1] >= 117
                        else None
                    )
                else:
                    ctx.cap_tv_win_legal = (
                        (ctx.cap_tok_pub_v[:, 34, 56] != 0)
                        if ctx.cap_tok_pub_v is not None
                        else (
                            (
                                (ctx.cap_v_cur["desc_bk"][:, :, 1] == 9)
                                | (ctx.cap_v_cur["desc_bk"][:, :, 1] == 10)
                            ).any(axis=1)
                            if ctx.has_desc_bk
                            else None
                        )
                    )
                    ctx.cap_tv_opp_threat = (
                        (
                            (ctx.cap_tok_pub_v[:, 35:38, 26] != 0)
                            | (ctx.cap_tok_pub_v[:, 35:38, 33] >= 0x3F00)
                        ).any(axis=1)
                        if ctx.cap_tok_pub_v is not None
                        else None
                    )
                    ctx.cap_tv_cb_or_still4th = (
                        (
                            (
                                (
                                    np.asarray(ctx.cap_tok_pub_v[:, 38, 114], dtype=np.uint32)
                                    << np.uint32(16)
                                ).view(np.float32)
                                > 0.5
                            )
                            | (
                                (
                                    np.asarray(ctx.cap_tok_pub_v[:, 38, 116], dtype=np.uint32)
                                    << np.uint32(16)
                                ).view(np.float32)
                                > 0.5
                            )
                        )
                        if (ctx.cap_tok_pub_v is not None and ctx.cap_tok_pub_v.shape[-1] >= 117)
                        else None
                    )
                ctx.cap_tv_round_id = (
                    (np.asarray(ctx.cap_v_cur["round_key"], dtype=np.int32) >> 8)
                    if ctx.has_round_key
                    else None
                )
                ctx.cap_tv_idx = self._tv_ring.select_capture_indices(
                    ctx.cap_cohort_idx,
                    ctx.cap_v_cur["legal_counts"],
                    ctx.cap_pre_call_opp,
                    ctx.cap_pre_riichi_opp,
                    hero_mask=ctx.cap_tv_hero_mask,
                    win_legal=ctx.cap_tv_win_legal,
                    opp_threat=ctx.cap_tv_opp_threat,
                    round_id=ctx.cap_tv_round_id,
                    scores4=ctx.cap_v_cur.get("scores4"),
                    actor_seat=ctx.cap_v_cur.get("actor_seat"),
                    cb_or_still4th=ctx.cap_tv_cb_or_still4th,
                )
        if ctx.cap_tv_idx.size > 0:
            if ctx.has_desc_bk:
                ctx.cap_ch_desc_sub = ctx.cap_v_cur["desc_bk"][
                    ctx.cap_tv_idx, ctx.cap_ch_local_np[ctx.cap_tv_idx]
                ]
            else:
                ctx.cap_flat_ch_sub = (
                    np.asarray(ctx.cap_v_cur["cand_offsets"][ctx.cap_tv_idx], dtype=np.int32)
                    + ctx.cap_ch_local_np[ctx.cap_tv_idx]
                )
                ctx.cap_ch_desc_sub = ctx.cap_v_cur["desc_compact"][ctx.cap_flat_ch_sub]
            ctx.cap_tok_sub = (
                (
                    ctx.cap_v_cur["tok_tile_u32"][ctx.cap_tv_idx],
                    ctx.cap_v_cur["tok_meta_u16"][ctx.cap_tv_idx],
                )
                if self._packed_tok_pub
                else ctx.cap_v_cur["tok_pub_u16"][ctx.cap_tv_idx]
            )
            ctx.cap_priv_sub = ctx.cap_v_cur["priv_extra_u16"][ctx.cap_tv_idx]
            ctx.cap_ev_sub = ctx.cap_v_cur["events_u32"][ctx.cap_tv_idx]
            ctx.cap_el_sub = np.asarray(ctx.cap_v_cur["event_lens"][ctx.cap_tv_idx], dtype=np.int32)
            ctx.cap_seat_sub = np.asarray(
                ctx.cap_v_cur["actor_seat"][ctx.cap_tv_idx], dtype=np.int8
            )
            ctx.cap_tok_ext_sub = (
                ctx.cap_v_cur["tok_ext_u16"][ctx.cap_tv_idx] if ctx.has_tok_ext_v0 else None
            )
            ctx.cap_ch_cf_sub = (
                ctx.cap_v_cur["cand_feat_u16"][ctx.cap_tv_idx, ctx.cap_ch_local_np[ctx.cap_tv_idx]]
                if ctx.has_cand_feat_v0
                else None
            )
            ctx.cap_u4_act_sub = None
            if (
                self._use_multi_utility
                and (self._u4_seat_prof_id is not None)
                and (self._mu_u4_table_np is not None)
            ):
                ctx.cap_tv_prof_act = self._u4_seat_prof_id[ctx.cap_cohort_idx][
                    ctx.cap_tv_idx, ctx.cap_seat_sub.astype(np.int32) & 3
                ]
                ctx.cap_u4_act_sub = self._mu_u4_table_np[ctx.cap_tv_prof_act].astype(
                    np.float32, copy=True
                )
            if self._tv_worker is not None:
                ctx.tv_cap_futs.append(
                    self._tv_worker.submit(
                        self._tv_ring.store_captured_rows,
                        ctx.cap_cohort_idx,
                        ctx.cap_tv_idx,
                        ctx.cap_tok_sub,
                        ctx.cap_priv_sub,
                        ctx.cap_ev_sub,
                        ctx.cap_el_sub,
                        ctx.cap_ch_desc_sub,
                        ctx.cap_seat_sub,
                        ctx.cap_tok_ext_sub,
                        ctx.cap_ch_cf_sub,
                        ctx.cap_u4_act_sub,
                    )
                )
            else:
                self._tv_ring.store_captured_rows(
                    ctx.cap_cohort_idx,
                    ctx.cap_tv_idx,
                    ctx.cap_tok_sub,
                    ctx.cap_priv_sub,
                    ctx.cap_ev_sub,
                    ctx.cap_el_sub,
                    ctx.cap_ch_desc_sub,
                    ctx.cap_seat_sub,
                    ctx.cap_tok_ext_sub,
                    ctx.cap_ch_cf_sub,
                    ctx.cap_u4_act_sub,
                )
        ctx.t_roll_host_tv_s += time.perf_counter() - ctx.cap_t_tv0
    ctx.cap_t_loc = ctx.out_tick_c[ctx.cap_cohort_idx]
    if ctx.use_crn_key:
        assert ctx.crn_key_all_host is not None and ctx.crn_tmp_buf is not None
        ctx.cap_ck = ctx.crn_key_all_host[ctx.cap_cohort_idx, ctx.cap_t_loc]
        if ctx.has_quad_round:
            # P0-07: pack physical actor_seat into crn_key (28-bit positive int32):
            # [quad_gen:14 | round_key:12 | actor_seat:2] -> prevents 4-seat zero-sum VR collapse!
            ctx.cap_qg_v = ctx.cap_v_cur["quad_gen"]
            ctx.cap_rk_v_cur = ctx.cap_v_cur["round_key"]
            np.bitwise_and(
                ctx.cap_qg_v
                if ctx.cap_qg_v.dtype == np.int32
                else np.asarray(ctx.cap_qg_v, dtype=np.int32),
                0x3FFF,
                out=ctx.cap_ck,
            )
            np.left_shift(ctx.cap_ck, 14, out=ctx.cap_ck)
            np.bitwise_and(
                ctx.cap_rk_v_cur
                if ctx.cap_rk_v_cur.dtype == np.int32
                else np.asarray(ctx.cap_rk_v_cur, dtype=np.int32),
                0xFFF,
                out=ctx.crn_tmp_buf,
            )
            np.left_shift(ctx.crn_tmp_buf, 2, out=ctx.crn_tmp_buf)
            np.bitwise_or(ctx.cap_ck, ctx.crn_tmp_buf, out=ctx.cap_ck)
            if ctx.cap_actor_seat_cur is not None:
                np.bitwise_and(ctx.cap_actor_seat_cur, 3, out=ctx.crn_tmp_buf)
                np.bitwise_or(ctx.cap_ck, ctx.crn_tmp_buf, out=ctx.cap_ck)
        else:
            ctx.cap_ck.fill(1)
        if ctx.is_1v3_by_c is not None and ctx.is_1v3_any_by_c[ctx.cap_cohort_idx]:
            # P1-01: disable CRN-4 LOO on 1v3 quads where rolled actor_seat is disjoint across lanes.
            ctx.cap_ck[ctx.is_1v3_by_c[ctx.cap_cohort_idx]] = -1
    ctx._join_stage_cohort(ctx.cap_cohort_idx)
    ctx.cap_lp_chunk_cur = None
    ctx.cap_cs_chunk_cur = None
    if ctx.use_chunked_old_lp and ((ctx.cap_t_loc % ctx.K_stage) == (ctx.K_stage - 1)):
        ctx.cap_p_st_done = ctx.cap_t_loc // ctx.K_stage
        assert ctx.comb_all_host is not None
        ctx.cap_lp_chunk_cur = tuple(ctx.both_lp_c[ctx.cap_cohort_idx])
        ctx.both_lp_c[ctx.cap_cohort_idx].clear()
        ctx.cap_cs_chunk_cur = ctx.comb_all_host[
            ctx.cap_cohort_idx,
            ctx.cap_p_st_done * ctx.K_stage : (ctx.cap_p_st_done + 1) * ctx.K_stage,
        ]
        if not ctx.can_pipeline_sweeps:
            ctx.unpart_pending_q.append(
                (
                    ctx.cap_cohort_idx,
                    ctx.cap_p_st_done,
                    ctx.cap_lp_chunk_cur,
                    ctx.cap_cs_chunk_cur,
                )
            )
    if self._use_single_interv and ((ctx.cap_t_loc % ctx.K_si) == (ctx.K_si - 1)):
        ctx.cap_p_si_done = ctx.cap_t_loc // ctx.K_si
        ctx.cap_si_chunk_cur = tuple(ctx.si_recs_c[ctx.cap_cohort_idx])
        ctx.si_recs_c[ctx.cap_cohort_idx].clear()
        ctx.si_chunk_pending_q.append((ctx.cap_cohort_idx, ctx.cap_p_si_done, ctx.cap_si_chunk_cur))
