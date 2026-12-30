from __future__ import annotations

import time

import numpy as np

from ...config import SCORE_UNIT_PTS
from ...eval_tpu import _PL120_U
from ..raw_unpack_split import _decode_win_mask4
from .state import GenerationState


def capture_step_outcomes(self, ctx: GenerationState) -> None:
    if ctx.has_step_stats_ext:
        ctx.cap_st_ext_list = ctx.cap_v_next["step_stats_ext_u32"].tolist()
        (
            ctx.cap_st0,
            ctx.cap_st1,
            ctx.cap_st2,
            ctx.cap_st3,
            ctx.cap_st4,
            ctx.cap_st5,
            ctx.cap_st6,
            ctx.cap_st7,
            ctx.cap_step_kyokus,
            ctx.cap_step_terms,
            ctx.cap_step_ev_trunc,
        ) = ctx.cap_st_ext_list[:11]
        ctx.cap_step_call_ch_cnt = ctx.cap_st1
        ctx.cap_step_riichi_ch_cnt = ctx.cap_st3
        ctx.cap_step_win_ch_cnt = ctx.cap_st5
        ctx.cnt_call_opp += ctx.cap_st0
        ctx.cnt_call_ch += ctx.cap_st1
        ctx.cnt_riichi_opp += ctx.cap_st2
        ctx.cnt_riichi_ch += ctx.cap_st3
        ctx.cnt_win_leg += ctx.cap_st4
        ctx.cnt_win_ch += ctx.cap_st5
        ctx.cnt_ron += ctx.cap_st6
        ctx.cnt_tsumo += ctx.cap_st7
        ctx.cnt_kyoku += ctx.cap_step_kyokus
        ctx.cnt_games += ctx.cap_step_terms
        ctx.cap_has_term = ctx.cap_step_terms > 0
        ctx.cap_has_kyoku = ctx.cap_step_kyokus > 0
        if ctx.cap_has_term:
            ctx.cap_td_np[:] = ctx.cap_v_next["term_done"]
            ctx.cap_rk4_np[:] = ctx.cap_v_next["term_rank4"]
        if ctx.cap_has_kyoku:
            ctx.cap_kd_np[:] = ctx.cap_v_next["kyoku_done"]
    elif ctx.has_step_stats:
        (
            ctx.cap_st0,
            ctx.cap_st1,
            ctx.cap_st2,
            ctx.cap_st3,
            ctx.cap_st4,
            ctx.cap_st5,
            ctx.cap_st6,
            ctx.cap_st7,
            ctx.cap_step_kyokus,
            ctx.cap_step_terms,
        ) = ctx.cap_v_next["step_stats_u32"].tolist()
        ctx.cap_step_call_ch_cnt = ctx.cap_st1
        ctx.cap_step_riichi_ch_cnt = ctx.cap_st3
        ctx.cap_step_win_ch_cnt = ctx.cap_st5
        ctx.cnt_call_opp += ctx.cap_st0
        ctx.cnt_call_ch += ctx.cap_st1
        ctx.cnt_riichi_opp += ctx.cap_st2
        ctx.cnt_riichi_ch += ctx.cap_st3
        ctx.cnt_win_leg += ctx.cap_st4
        ctx.cnt_win_ch += ctx.cap_st5
        ctx.cnt_ron += ctx.cap_st6
        ctx.cnt_tsumo += ctx.cap_st7
        ctx.cnt_kyoku += ctx.cap_step_kyokus
        ctx.cnt_games += ctx.cap_step_terms
        ctx.cap_has_term = ctx.cap_step_terms > 0
        ctx.cap_has_kyoku = ctx.cap_step_kyokus > 0
        if ctx.cap_has_term:
            ctx.cap_td_np[:] = ctx.cap_v_next["term_done"]
            ctx.cap_rk4_np[:] = ctx.cap_v_next["term_rank4"]
        if ctx.cap_has_kyoku:
            ctx.cap_kd_np[:] = ctx.cap_v_next["kyoku_done"]
    else:
        ctx.cap_td_np[:] = ctx.cap_v_next["term_done"]
        ctx.cap_kd_np[:] = ctx.cap_v_next["kyoku_done"]
        ctx.cap_rk4_np[:] = ctx.cap_v_next["term_rank4"]
        ctx.cap_step_call_ch_cnt = int(np.sum(ctx.cap_v_next["step_call_chosen"]))
        ctx.cap_step_riichi_ch_cnt = int(np.sum(ctx.cap_v_next["step_riichi_ch"]))
        ctx.cap_step_win_ch_cnt = int(np.sum(ctx.cap_v_next["step_win_chosen"]))
        ctx.cnt_call_opp += int(np.sum(ctx.cap_v_next["step_call_opp"]))
        ctx.cnt_call_ch += ctx.cap_step_call_ch_cnt
        ctx.cnt_riichi_opp += int(np.sum(ctx.cap_v_next["step_riichi_opp"]))
        ctx.cnt_riichi_ch += ctx.cap_step_riichi_ch_cnt
        ctx.cnt_win_leg += int(np.sum(ctx.cap_v_next["step_win_legal"]))
        ctx.cnt_win_ch += ctx.cap_step_win_ch_cnt
        ctx.cnt_ron += int(np.sum(ctx.cap_v_next["step_ron"]))
        ctx.cnt_tsumo += int(np.sum(ctx.cap_v_next["step_tsumo"]))
        ctx.cap_step_kyokus = int(np.sum(ctx.cap_kd_np))
        ctx.cap_step_terms = int(np.sum(ctx.cap_td_np))
        ctx.cnt_kyoku += ctx.cap_step_kyokus
        ctx.cnt_games += ctx.cap_step_terms
        ctx.cap_has_term = ctx.cap_step_terms > 0
        ctx.cap_has_kyoku = ctx.cap_step_kyokus > 0
    if self._use_single_interv:
        if ctx.cap_has_term:
            np.copyto(self._si_pending_term_done[ctx.cap_cohort_idx], ctx.cap_td_np)
        else:
            self._si_pending_term_done[ctx.cap_cohort_idx].fill(False)
    if ctx.outs_open_win4 is not None and ctx.cap_has_kyoku:
        if ctx.has_kyoku_open_win_mask:
            ctx.outs_open_win4[ctx.cap_cohort_idx, ctx.cap_t_loc] = _decode_win_mask4(
                ctx.cap_v_next["kyoku_open_win_mask"], ctx.seat_bit_shifts
            )
        elif (
            ctx.has_kyoku_open_mask
            and ctx.has_step_win_chosen
            and (ctx.seat_bit_shifts is not None)
        ):
            ctx.cap_om_u8 = np.asarray(ctx.cap_v_next["kyoku_open_mask"], dtype=np.uint8)[:, None]
            ctx.cap_open_bits = ((ctx.cap_om_u8 >> ctx.seat_bit_shifts) & np.uint8(1)) != 0
            ctx.cap_wch_b = (
                np.asarray(ctx.cap_v_next["step_win_chosen"], dtype=np.uint8)[:, None] > 0
            )
            ctx.outs_open_win4[ctx.cap_cohort_idx, ctx.cap_t_loc] = (
                ctx.cap_open_bits & (ctx.cap_ds4_np > 0.0) & ctx.cap_wch_b
            )
    if ctx.outs_dama_win4 is not None and ctx.cap_has_kyoku and ctx.has_kyoku_dama_win_mask:
        ctx.outs_dama_win4[ctx.cap_cohort_idx, ctx.cap_t_loc] = _decode_win_mask4(
            ctx.cap_v_next["kyoku_dama_win_mask"], ctx.seat_bit_shifts
        )
    if ctx.outs_riichi_decl4 is not None:
        assert ctx.cap_pre_seat_rii is not None and ctx.cap_pre_rii_act is not None
        if ctx.has_step_riichi_ch:
            ctx.cap_rii_ch_b = (
                np.asarray(ctx.cap_v_next["step_riichi_ch"], dtype=np.uint8) > 0
            ) | ctx.cap_pre_rii_act
        else:
            ctx.cap_rii_ch_b = ctx.cap_pre_rii_act
        ctx.cap_dst_rii = ctx.outs_riichi_decl4[ctx.cap_cohort_idx, ctx.cap_t_loc]
        ctx.cap_dst_rii.fill(False)
        if ctx.cap_rii_ch_b.any():
            ctx.cap_r_idx = np.flatnonzero(ctx.cap_rii_ch_b)
            ctx.cap_dst_rii[ctx.cap_r_idx, ctx.cap_pre_seat_rii[ctx.cap_r_idx]] = True
    if self._use_vr2:
        assert ctx.aivat_delta20_host is not None
        np.copyto(
            ctx.aivat_delta20_host[ctx.cap_cohort_idx, ctx.cap_t_loc],
            ctx.cap_v_next["aivat_delta28"]
            if ctx.has_aivat_delta28
            else ctx.cap_v_next["aivat_step_delta"],
        )
    if ctx.has_draw_cv37_views:
        assert (
            ctx.draw_obs_host is not None
            and ctx.draw_u37_host is not None
            and ctx.draw_is_new_host is not None
            and ctx.draw_seat_host is not None
        )
        np.copyto(
            ctx.draw_obs_host[ctx.cap_cohort_idx, ctx.cap_t_loc],
            ctx.cap_v_next["draw_obs_tile37"],
        )
        np.copyto(
            ctx.draw_u37_host[ctx.cap_cohort_idx, ctx.cap_t_loc],
            ctx.cap_v_next["draw_u37_u8"],
        )
        np.copyto(
            ctx.draw_is_new_host[ctx.cap_cohort_idx, ctx.cap_t_loc],
            ctx.cap_v_next["draw_is_new"],
        )
        np.copyto(
            ctx.draw_seat_host[ctx.cap_cohort_idx, ctx.cap_t_loc],
            ctx.cap_v_next["draw_seat"],
        )
    if ctx.cap_use_1barrier_tick and (ctx.cap_st_ext_list is not None):
        ctx.cnt_hero_riichi_decl += ctx.cap_st_ext_list[15]
        ctx.cnt_hero_wins += ctx.cap_st_ext_list[16]
        if not ctx.has_kyoku_open_mask:
            ctx.cnt_hero_call_ch += ctx.cap_st_ext_list[19]
    elif ctx.cap_pre_is_hero_step is not None:
        if ctx.has_step_riichi_ch and ctx.cap_step_riichi_ch_cnt > 0:
            ctx.cnt_hero_riichi_decl += int(
                np.sum(
                    (np.asarray(ctx.cap_v_next["step_riichi_ch"], dtype=np.uint8) > 0)
                    & ctx.cap_pre_is_hero_step
                )
            )
        if ctx.has_step_win_chosen and ctx.cap_step_win_ch_cnt > 0:
            ctx.cnt_hero_wins += int(
                np.sum(
                    (np.asarray(ctx.cap_v_next["step_win_chosen"], dtype=np.uint8) > 0)
                    & ctx.cap_pre_is_hero_step
                )
            )
        if (
            (not ctx.has_kyoku_open_mask)
            and ctx.has_step_call_chosen
            and ctx.cap_step_call_ch_cnt > 0
        ):
            ctx.cnt_hero_call_ch += int(
                np.sum(
                    (np.asarray(ctx.cap_v_next["step_call_chosen"], dtype=np.uint8) > 0)
                    & ctx.cap_pre_is_hero_step
                )
            )
    else:
        ctx.cnt_hero_riichi_decl += ctx.cap_step_riichi_ch_cnt
        ctx.cnt_hero_wins += ctx.cap_step_win_ch_cnt
        if not ctx.has_kyoku_open_mask:
            ctx.cnt_hero_call_ch += ctx.cap_step_call_ch_cnt
    ctx.cap_kd_idx_h = None
    if ctx.cap_has_kyoku:
        if ctx.kd_ron_host is not None:
            np.copyto(
                ctx.kd_ron_host[ctx.cap_cohort_idx, ctx.cap_t_loc],
                ctx.cap_v_next["step_ron"],
            )
        if ctx.kd_open_host is not None:
            np.copyto(
                ctx.kd_open_host[ctx.cap_cohort_idx, ctx.cap_t_loc],
                ctx.cap_v_next["kyoku_open_mask"],
            )
        if ctx.kd_dama_host is not None:
            np.copyto(
                ctx.kd_dama_host[ctx.cap_cohort_idx, ctx.cap_t_loc],
                ctx.cap_v_next["kyoku_dama_win_mask"],
            )
        if ctx.kd_hm_host is not None and ctx.cap_hm_pre_step is not None:
            np.copyto(ctx.kd_hm_host[ctx.cap_cohort_idx, ctx.cap_t_loc], ctx.cap_hm_pre_step)
        if ctx.use_vgrp and (self._vgrp_oracle is not None) and ctx.has_scores4:
            ctx.cap_kd_idx_h = np.flatnonzero(ctx.cap_kd_np)
    if self._use_imag_deal and ctx.cap_has_kyoku:
        ctx.pool.capture_imag_deals(ctx.cap_cohort_idx, ctx.cap_t_loc)
    if self._s34_archive is not None and ctx.cap_has_kyoku:
        self._s34_archive.record_from_views(
            ctx.cap_v_next,
            ctx.cap_kd_np,
            ctx.cap_td_np,
            u4_seat_prof_c=(
                self._u4_seat_prof_id[ctx.cap_cohort_idx]
                if (self._use_multi_utility and self._u4_seat_prof_id is not None)
                else None
            ),
        )
    if ctx.use_vgrp and ctx.cap_has_kyoku and (self._vgrp_oracle is not None) and ctx.has_scores4:
        assert ctx.cap_kd_idx_h is not None
        ctx.cap_k_idx = (
            (
                ctx.cap_kd_idx_h[~ctx.cap_td_np[ctx.cap_kd_idx_h]]
                if ctx.cap_has_term
                else ctx.cap_kd_idx_h
            ).astype(np.int32)
            if ctx.cap_kd_idx_h.size > 0
            else np.empty((0,), dtype=np.int32)
        )
        if ctx.cap_k_idx.size > 0:
            ctx.cap_sc_pts = (
                np.asarray(ctx.cap_v_next["scores4"][ctx.cap_k_idx], dtype=np.float32)
                * SCORE_UNIT_PTS
            )
            ctx.cap_rk_v = (
                np.asarray(ctx.cap_v_next["round_key"][ctx.cap_k_idx], dtype=np.int32)
                if ctx.has_round_key
                else np.zeros((ctx.cap_k_idx.size,), dtype=np.int32)
            )
            ctx.cap_kyo_v = (
                np.asarray(ctx.cap_v_next["kyotaku"][ctx.cap_k_idx], dtype=np.int32)
                if ctx.has_kyotaku
                else np.zeros((ctx.cap_k_idx.size,), dtype=np.int32)
            )
            ctx.cap_idlr_v = (
                np.asarray(ctx.cap_v_next["init_dealer"][ctx.cap_k_idx], dtype=np.int32)
                if ctx.has_init_dealer
                else np.zeros((ctx.cap_k_idx.size,), dtype=np.int32)
            )
            ctx.vgrp_req_c[ctx.cap_cohort_idx].append(
                (
                    ctx.cap_t_loc,
                    ctx.cap_k_idx,
                    ctx.cap_sc_pts,
                    ctx.cap_rk_v,
                    ctx.cap_kyo_v,
                    ctx.cap_idlr_v,
                )
            )
    if (
        ctx.use_league
        and ctx.cap_has_term
        and (self._seat_hero_mask is not None)
        and (self._seat_opp_slot is not None)
    ):
        ctx.cap_done_idx = np.flatnonzero(ctx.cap_td_np)
        # Online zero-cost per-seat PL120 attribution BEFORE resampling terminated seats
        ctx.cap_hm_cur = self._seat_hero_mask[ctx.cap_cohort_idx]
        ctx.cap_sos_cur = self._seat_opp_slot[ctx.cap_cohort_idx]
        for _omp_loop_19 in ctx.cap_done_idx:
            ctx.cap_g_loc_np = _omp_loop_19
            ctx.cap_g_loc = int(ctx.cap_g_loc_np)
            ctx.cap_hm_g = ctx.cap_hm_cur[ctx.cap_g_loc]
            ctx.cap_n_h = int(np.sum(ctx.cap_hm_g))
            if 0 < ctx.cap_n_h < 4:
                ctx.cap_n_opp_g = 4 - ctx.cap_n_h
                ctx.cap_w_seat = 1.0 / float(ctx.cap_n_opp_g)
                ctx.cap_pl4 = _PL120_U[np.clip(ctx.cap_rk4_np[ctx.cap_g_loc], 0, 3)]
                ctx.cap_hero_pl = float(np.mean(ctx.cap_pl4[ctx.cap_hm_g]))
                for _omp_loop_20 in range(4):
                    ctx.cap_seat_i = _omp_loop_20
                    ctx.cap_s_id = int(ctx.cap_sos_cur[ctx.cap_g_loc, ctx.cap_seat_i])
                    if ctx.cap_s_id >= 0:
                        ctx.cap_seat_diff = (
                            ctx.cap_w_seat
                            * 0.75
                            * (ctx.cap_hero_pl - float(ctx.cap_pl4[ctx.cap_seat_i]))
                        )
                        ctx.league_slot_sum[ctx.cap_s_id] = (
                            ctx.league_slot_sum.get(ctx.cap_s_id, 0.0) + ctx.cap_seat_diff
                        )
                        ctx.league_slot_cnt[ctx.cap_s_id] = (
                            ctx.league_slot_cnt.get(ctx.cap_s_id, 0.0) + ctx.cap_w_seat
                        )
        if ctx.use_pre_repl_league:
            assert (
                self._seat_repl_hero_mask is not None
                and self._seat_repl_opp_slot is not None
                and self._seat_repl_minor_u8 is not None
                and self._seat_minor_u8 is not None
            )
            ctx.cap_r_hm_c = self._seat_repl_hero_mask[ctx.cap_cohort_idx]
            ctx.cap_r_sos_c = self._seat_repl_opp_slot[ctx.cap_cohort_idx]
            ctx.cap_r_min_c = self._seat_repl_minor_u8[ctx.cap_cohort_idx]
            self._seat_hero_mask[ctx.cap_cohort_idx][ctx.cap_done_idx] = ctx.cap_r_hm_c[
                ctx.cap_done_idx
            ]
            self._seat_opp_slot[ctx.cap_cohort_idx][ctx.cap_done_idx] = ctx.cap_r_sos_c[
                ctx.cap_done_idx
            ]
            self._seat_minor_u8[ctx.cap_cohort_idx][ctx.cap_done_idx] = ctx.cap_r_min_c[
                ctx.cap_done_idx
            ]
            if ctx.crn_quad_repl:
                ctx.cap_qgen_next = np.asarray(ctx.cap_v_next["quad_gen"], dtype=np.int32)
                for _omp_loop_21 in ctx.cap_done_idx:
                    ctx.cap_g_loc_np = _omp_loop_21
                    ctx.cap_g_loc = int(ctx.cap_g_loc_np)
                    ctx.cap_q_id = ctx.cap_g_loc >> 2
                    ctx.cap_k_lane = ctx.cap_g_loc & 3
                    ctx.cap_qg_cur_n = int(ctx.cap_qgen_next[ctx.cap_g_loc])
                    ctx.cap_q_key_cur = (
                        ctx.cap_cohort_idx,
                        ctx.cap_q_id,
                        ctx.cap_qg_cur_n,
                    )
                    ctx.cap_ent_cur = self._crn_quad_pending_masks.get(ctx.cap_q_key_cur)
                    if ctx.cap_ent_cur is not None:
                        ctx.cap_hm4_c, ctx.cap_sos4_c, ctx.cap_used_cnt = ctx.cap_ent_cur
                        if ctx.cap_used_cnt + 1 >= 4:
                            self._crn_quad_pending_masks.pop(ctx.cap_q_key_cur, None)
                        else:
                            self._crn_quad_pending_masks[ctx.cap_q_key_cur] = (
                                ctx.cap_hm4_c,
                                ctx.cap_sos4_c,
                                ctx.cap_used_cnt + 1,
                            )
                    ctx.cap_qg_after = (ctx.cap_qg_cur_n + 1) & 0x7FFFFFFF
                    ctx.cap_q_key_aft = (
                        ctx.cap_cohort_idx,
                        ctx.cap_q_id,
                        ctx.cap_qg_after,
                    )
                    ctx.cap_ent_aft = self._crn_quad_pending_masks.get(ctx.cap_q_key_aft)
                    if ctx.cap_ent_aft is None:
                        ctx.cap_hm4_a, ctx.cap_sos4_a = self._sample_league_tables(
                            4,
                            len(ctx.opp_list),
                            palette=self._cohort_palette[ctx.cap_cohort_idx],
                            palette_probs=self._cohort_palette_probs[ctx.cap_cohort_idx],
                            opp_weights=ctx.opp_w_norm,
                            opp_mass=ctx.opp_mass,
                            crn_quad_aligned=True,
                        )
                        self._crn_quad_pending_masks[ctx.cap_q_key_aft] = (
                            ctx.cap_hm4_a,
                            ctx.cap_sos4_a,
                            0,
                        )
                    else:
                        ctx.cap_hm4_a, ctx.cap_sos4_a, _ = ctx.cap_ent_aft
                    ctx.cap_r_hm_c[ctx.cap_g_loc] = ctx.cap_hm4_a[ctx.cap_k_lane]
                    ctx.cap_r_sos_c[ctx.cap_g_loc] = ctx.cap_sos4_a[ctx.cap_k_lane]
                    ctx.cap_r_min_c[ctx.cap_g_loc] = (~ctx.cap_hm4_a[ctx.cap_k_lane]).astype(
                        np.uint8
                    )
            else:
                ctx.cap_refill_hm, ctx.cap_refill_sos = self._sample_league_tables(
                    int(ctx.cap_done_idx.size),
                    len(ctx.opp_list),
                    palette=self._cohort_palette[ctx.cap_cohort_idx],
                    palette_probs=self._cohort_palette_probs[ctx.cap_cohort_idx],
                    opp_weights=ctx.opp_w_norm,
                    opp_mass=ctx.opp_mass,
                    crn_quad_aligned=False,
                )
                ctx.cap_r_hm_c[ctx.cap_done_idx] = ctx.cap_refill_hm
                ctx.cap_r_sos_c[ctx.cap_done_idx] = ctx.cap_refill_sos
                ctx.cap_r_min_c[ctx.cap_done_idx] = (~ctx.cap_refill_hm).astype(np.uint8)
        elif ctx.rl_cfg.crn_group == 4 and (ctx.Bc % 4 == 0) and ctx.has_quad_round:
            ctx.cap_qgen_next = np.asarray(ctx.cap_v_next["quad_gen"], dtype=np.int32)
            for _omp_loop_22 in ctx.cap_done_idx:
                ctx.cap_g_loc_np = _omp_loop_22
                ctx.cap_g_loc = int(ctx.cap_g_loc_np)
                ctx.cap_q_id = ctx.cap_g_loc >> 2
                ctx.cap_k_lane = ctx.cap_g_loc & 3
                ctx.cap_q_key = (
                    ctx.cap_cohort_idx,
                    ctx.cap_q_id,
                    int(ctx.cap_qgen_next[ctx.cap_g_loc]),
                )
                ctx.cap_entry = self._crn_quad_pending_masks.get(ctx.cap_q_key)
                if ctx.cap_entry is None:
                    ctx.cap_hm4, ctx.cap_sos4 = self._sample_league_tables(
                        4,
                        len(ctx.opp_list),
                        palette=self._cohort_palette[ctx.cap_cohort_idx],
                        palette_probs=self._cohort_palette_probs[ctx.cap_cohort_idx],
                        opp_weights=ctx.opp_w_norm,
                        opp_mass=ctx.opp_mass,
                        crn_quad_aligned=True,
                    )
                    self._crn_quad_pending_masks[ctx.cap_q_key] = (
                        ctx.cap_hm4,
                        ctx.cap_sos4,
                        1,
                    )
                else:
                    ctx.cap_hm4, ctx.cap_sos4, ctx.cap_used_cnt = ctx.cap_entry
                    if ctx.cap_used_cnt + 1 >= 4:
                        self._crn_quad_pending_masks.pop(ctx.cap_q_key, None)
                    else:
                        self._crn_quad_pending_masks[ctx.cap_q_key] = (
                            ctx.cap_hm4,
                            ctx.cap_sos4,
                            ctx.cap_used_cnt + 1,
                        )
                self._seat_hero_mask[ctx.cap_cohort_idx][ctx.cap_g_loc] = ctx.cap_hm4[
                    ctx.cap_k_lane
                ]
                self._seat_opp_slot[ctx.cap_cohort_idx][ctx.cap_g_loc] = ctx.cap_sos4[
                    ctx.cap_k_lane
                ]
        else:
            ctx.cap_new_hm, ctx.cap_new_sos = self._sample_league_tables(
                int(ctx.cap_done_idx.size),
                len(ctx.opp_list),
                palette=self._cohort_palette[ctx.cap_cohort_idx],
                palette_probs=self._cohort_palette_probs[ctx.cap_cohort_idx],
                opp_weights=ctx.opp_w_norm,
                opp_mass=ctx.opp_mass,
                crn_quad_aligned=False,
            )
            self._seat_hero_mask[ctx.cap_cohort_idx][ctx.cap_done_idx] = ctx.cap_new_hm
            self._seat_opp_slot[ctx.cap_cohort_idx][ctx.cap_done_idx] = ctx.cap_new_sos
        if ctx.is_1v3_by_c is not None:
            ctx.is_1v3_by_c[ctx.cap_cohort_idx] = (
                np.sum(self._seat_hero_mask[ctx.cap_cohort_idx], axis=-1) == 1
            )
            ctx.is_1v3_any_by_c[ctx.cap_cohort_idx] = bool(
                np.any(ctx.is_1v3_by_c[ctx.cap_cohort_idx])
            )
        if ctx.table_type_cur_c is not None and ctx.cap_done_idx.size > 0:
            ctx.table_type_cur_c[ctx.cap_cohort_idx][ctx.cap_done_idx] = np.sum(
                ~self._seat_hero_mask[ctx.cap_cohort_idx][ctx.cap_done_idx],
                axis=-1,
                dtype=np.uint8,
            )
        if self._evicted_straggler_pool:
            self._gc_evicted_stragglers()
    if self._tv_ring is not None and ctx.cap_has_term:
        ctx.cap_t_tvc0 = time.perf_counter()
        if self._tv_worker is not None:
            ctx.tv_commit_futs.append(
                self._tv_worker.submit(
                    self._tv_ring.commit_terminals,
                    ctx.cap_cohort_idx,
                    ctx.cap_td_np,
                    ctx.cap_rk4_np,
                )
            )
        else:
            ctx.tv_verified_this_gen += self._tv_ring.commit_terminals(
                ctx.cap_cohort_idx, ctx.cap_td_np, ctx.cap_rk4_np
            )
        ctx.t_roll_host_tv_s += time.perf_counter() - ctx.cap_t_tvc0
    if self._use_multi_utility and ctx.cap_has_term and (self._u4_seat_prof_id is not None):
        ctx.cap_done_mu_idx = np.flatnonzero(ctx.cap_td_np)
        if ctx.cap_done_mu_idx.size > 0:
            self._u4_seat_prof_id[ctx.cap_cohort_idx][ctx.cap_done_mu_idx] = self._mu_rng.choice(
                self._mu_k,
                size=(int(ctx.cap_done_mu_idx.size), 4),
                p=self._mu_probs_np,
            ).astype(np.int32)
